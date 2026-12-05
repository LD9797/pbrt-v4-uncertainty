// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_NRC_FEATURE_EXTRACTOR_H
#define PBRT_NRC_FEATURE_EXTRACTOR_H

#include <pbrt/pbrt.h>

#include <pbrt/base/bxdf.h>
#include <pbrt/film.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/vecmath.h>

namespace pbrt {

class BSDF;

namespace nrc {

// 36 position + 2 direction + 2 normal + 1 roughness + 6 reflectance
// + NSpectrumSamples wavelengths + 2 padding values.
constexpr uint32_t kNRCInputDims = 49 + NSpectrumSamples;

struct FeatureContext {
    const BSDF &bsdf;
    BxDF bxdf;
    Point3f position;
    Vector3f wo;
    Normal3f shadingNormal;
    Bounds3f sceneBounds;
    SampledWavelengths lambda;
    const Film &film;
};

struct FeatureOutput {
    float *inputs;         // kNRCInputDims floats
    float *reflectance;    // NSpectrumSamples floats
    float *channelWeight;  // NSpectrumSamples floats
};

// Called from a wavefront material-evaluation kernel for either a render
// query or a training-suffix vertex. All output arrays must be device-accessible.
PBRT_CPU_GPU void ExtractFeatures(const FeatureContext &context, FeatureOutput output);

}  // namespace nrc
}  // namespace pbrt

#endif  // PBRT_NRC_FEATURE_EXTRACTOR_H