// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/nrc/nrc_integrator_hooks.h>

#include <pbrt/nrc/nrc.h>
#include <pbrt/options.h>
#include <pbrt/util/image.h>
#include <pbrt/util/log.h>
#include <pbrt/wavefront/integrator.h>

#include <algorithm>
#include <cmath>

#include <cuda_runtime.h>

namespace pbrt::nrc {

void ResetSampleBuffers(WavefrontPathIntegrator &integrator) {
    if (!integrator.nrcCache)
        return;

    integrator.nrcSuffixNEEGenCount = integrator.nrcSuffixNEEVisCount = 0;
    integrator.nrcSuffixNEEGenMax = integrator.nrcSuffixNEEVisMax = 0.f;

    float *inputs = integrator.nrcInputs;
    float *targets = integrator.nrcTargets;
    uint8_t *valid = integrator.nrcValid;
    uint8_t *reachedQueryVertex = integrator.nrcReachedQueryVertex;
    uint8_t *trainingPath = integrator.nrcTrainingPath;
    uint8_t *renderQuery = integrator.nrcRenderQuery;
    uint8_t *renderQueryDepth = integrator.nrcRenderQueryDepth;
    float *spreadAccum = integrator.nrcPathSpreadAccum;
    float *a0 = integrator.nrcPathA0;
    uint8_t *suffixActive = integrator.nrcSuffixActive;
    uint8_t *suffixLen = integrator.nrcSuffixLen;
    uint8_t *suffixTerminatedByHeuristic = integrator.nrcSuffixTerminatedByHeuristic;
    float *suffixSpreadAccum = integrator.nrcSuffixSpreadAccum;
    float *suffixA0 = integrator.nrcSuffixA0;
    const uint32_t batch = integrator.nrcBatchSize;
    constexpr uint32_t inputDims = kNRCInputDims;
    constexpr uint32_t outputDims = WavefrontPathIntegrator::kNRCOutputDims;
    integrator.ParallelFor(
        "NRC reset", batch, [=] PBRT_CPU_GPU(int i) {
            valid[i] = 0;
            reachedQueryVertex[i] = 0;
            trainingPath[i] = 0;
            renderQuery[i] = 0;
            renderQueryDepth[i] = 0;
            spreadAccum[i] = 0.f;
            a0[i] = 0.f;
            suffixActive[i] = 0;
            suffixLen[i] = 0;
            suffixTerminatedByHeuristic[i] = 0;
            suffixSpreadAccum[i] = 0.f;
            suffixA0[i] = 0.f;
            for (int c = 0; c < (int)inputDims; ++c)
                inputs[i * (int)inputDims + c] = 0.f;
            for (int c = 0; c < (int)outputDims; ++c)
                targets[i * (int)outputDims + c] = 0.f;
        });
}

void InferenceForRenderPaths(WavefrontPathIntegrator &integrator) {
    if (!integrator.nrcCache || !integrator.nrcWarmedUp)
        return;

    integrator.nrcCache->Inference(integrator.nrcInputs,
                                   integrator.nrcInferenceOutputs);
    cudaDeviceSynchronize();

    const uint8_t *renderQuery = integrator.nrcRenderQuery;
    const float *outputs = integrator.nrcInferenceOutputs;
    const float *snapshotBeta = integrator.nrcSnapshotBeta;
    const float *reflectance = integrator.nrcReflectance;
    auto *psState = &integrator.pixelSampleState;
    const uint32_t batch = integrator.nrcBatchSize;
    constexpr uint32_t outputDims = WavefrontPathIntegrator::kNRCOutputDims;
    integrator.ParallelFor(
        "NRC render substitution", batch, [=] PBRT_CPU_GPU(int i) {
            if (!renderQuery[i])
                return;
            // Restore spectral radiance from the network's factored output
            // and weight it by the prefix throughput at the query vertex.
            SampledSpectrum predicted;
            for (int c = 0; c < NSpectrumSamples; ++c) {
                float networkValue = std::max(0.f, outputs[i * (int)outputDims + c]);
                float r = std::max(reflectance[i * NSpectrumSamples + c], 1e-3f);
                predicted[c] = networkValue * r;
            }
            SampledSpectrum beta;
            for (int c = 0; c < NSpectrumSamples; ++c)
                beta[c] = snapshotBeta[i * NSpectrumSamples + c];

            SampledSpectrum Lprev = psState->L[i];
            psState->L[i] = Lprev + beta * predicted;
        });
}

void UpdateTrainingTile(WavefrontPathIntegrator &integrator, uint32_t generatedRecords) {
    if (generatedRecords == 0)
        return;

    constexpr float target = float(WavefrontPathIntegrator::kNRCTrainingBudget);
    float ratio = float(generatedRecords) / target;
    if (ratio >= 1.f - WavefrontPathIntegrator::kNRCTileTolerance &&
        ratio <= 1.f + WavefrontPathIntegrator::kNRCTileTolerance)
        return;
    ratio = Clamp(ratio, 0.5f, 2.f);

    float currentArea = float(integrator.nrcTrainingTileW * integrator.nrcTrainingTileH);
    float desiredArea = Clamp(currentArea * ratio, 4.f, 128.f);
    int bestW = integrator.nrcTrainingTileW;
    int bestH = integrator.nrcTrainingTileH;
    float bestScore = Infinity;

    for (int h = 1; h <= 16; ++h) {
        for (int w = h; w <= 32; ++w) {
            float area = float(w * h);
            float areaError = std::abs(area - desiredArea) / desiredArea;
            float aspect = float(w) / float(h);
            float aspectError = std::abs(aspect - 2.f);
            float score = areaError + 0.05f * aspectError;
            if (score < bestScore) {
                bestScore = score;
                bestW = w;
                bestH = h;
            }
        }
    }

    if (Options->nrcDebug) {
        fprintf(stderr,
                "NRC TILE: generated=%u target=%u "
                "old=%dx%d desiredArea=%.2f new=%dx%d\n",
                generatedRecords, WavefrontPathIntegrator::kNRCTrainingBudget,
                integrator.nrcTrainingTileW, integrator.nrcTrainingTileH,
                desiredArea, bestW, bestH);
    }

    integrator.nrcTrainingTileW = bestW;
    integrator.nrcTrainingTileH = bestH;
}

void DumpPredictedImage(const WavefrontPathIntegrator &integrator,
                        const std::string &filename) {
    if (!integrator.nrcPredictedRGB)
        return;
    const int W = integrator.nrcResolution.x;
    const int H = integrator.nrcResolution.y;
    std::string chNames[3] = {"R", "G", "B"};
    Image img(PixelFormat::Float, Point2i(W, H),
              pstd::span<const std::string>(chNames, 3));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c)
                img.SetChannel({x, y}, c,
                               integrator.nrcPredictedRGB[(y * W + x) * 3 + c]);
    ImageMetadata metadata;
    if (img.Write(filename, metadata))
        LOG_VERBOSE("NRC: wrote predicted image %s (%dx%d)", filename.c_str(), W, H);
    else
        LOG_ERROR("NRC: failed to write predicted image %s", filename.c_str());
}

}  // namespace pbrt::nrc