// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_NRC_INTEGRATOR_HOOKS_H
#define PBRT_NRC_INTEGRATOR_HOOKS_H

#include <pbrt/pbrt.h>

#include <cstdint>
#include <string>

namespace pbrt {

class WavefrontPathIntegrator;

namespace nrc {

// Host-side orchestration for the existing wavefront NRC state. The wavefront
// integrator still owns the buffers needed by its camera/material GPU kernels.
void ResetSampleBuffers(WavefrontPathIntegrator &integrator);
void InferenceForRenderPaths(WavefrontPathIntegrator &integrator);
void UpdateTrainingTile(WavefrontPathIntegrator &integrator, uint32_t generatedRecords);
void DumpPredictedImage(const WavefrontPathIntegrator &integrator,
                        const std::string &filename);

}  // namespace nrc
}  // namespace pbrt

#endif  // PBRT_NRC_INTEGRATOR_HOOKS_H