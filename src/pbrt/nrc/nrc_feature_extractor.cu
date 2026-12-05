// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/nrc/nrc_feature_extractor.h>

#include <pbrt/bsdf.h>
#include <pbrt/bxdfs.h>

#include <cmath>

namespace pbrt::nrc {

PBRT_CPU_GPU void ExtractFeatures(const FeatureContext &ctx, FeatureOutput out) {
    constexpr int nRhoSamples = 16;
    const Float ucRho[nRhoSamples] = {
        0.75741637, 0.37870818, 0.7083487, 0.18935409, 0.9149363, 0.35417435,
        0.5990858,  0.09467703, 0.8578725, 0.45746812, 0.686759,  0.17708716,
        0.9674518,  0.2995429,  0.5083201, 0.047338516};
    const Point2f uRho[nRhoSamples] = {
        Point2f(0.855985, 0.570367), Point2f(0.381823, 0.851844),
        Point2f(0.285328, 0.764262), Point2f(0.733380, 0.114073),
        Point2f(0.542663, 0.344465), Point2f(0.127274, 0.414848),
        Point2f(0.964700, 0.947162), Point2f(0.594089, 0.643463),
        Point2f(0.095109, 0.170369), Point2f(0.825444, 0.263359),
        Point2f(0.429467, 0.454469), Point2f(0.244460, 0.816459),
        Point2f(0.756135, 0.731258), Point2f(0.516165, 0.152852),
        Point2f(0.180888, 0.214174), Point2f(0.898579, 0.503897)};

    // Reflectance factorization: R = alpha + beta. For dielectrics, sample
    // only the reflection lobe at this direction; conductor rho is already
    // reflection-only. Other materials retain the existing diffuse fallback.
    SampledSpectrum alpha(0.f), beta(0.f);
    if (const auto *diffuse = ctx.bxdf.CastOrNullptr<DiffuseBxDF>()) {
        alpha = diffuse->GetR();
    } else if (const auto *dielectric = ctx.bxdf.CastOrNullptr<DielectricBxDF>()) {
        Vector3f woLocal = ctx.bsdf.RenderToLocal(ctx.wo);
        if (woLocal.z != 0) {
            for (int i = 0; i < nRhoSamples; ++i) {
                pstd::optional<BSDFSample> bs = dielectric->Sample_f(
                    woLocal, ucRho[i], uRho[i], TransportMode::Radiance,
                    BxDFReflTransFlags::Reflection);
                if (bs && bs->pdf > 0)
                    beta += bs->f * AbsCosTheta(bs->wi) / bs->pdf;
            }
            beta /= nRhoSamples;
        }
    } else if (ctx.bxdf.CastOrNullptr<ConductorBxDF>()) {
        beta = ctx.bsdf.rho(ctx.wo, ucRho, uRho);
    } else {
        alpha = ctx.bsdf.rho(ctx.wo, ucRho, uRho);
    }

    SampledSpectrum reflectance = alpha + beta;
    for (int c = 0; c < NSpectrumSamples; ++c)
        out.reflectance[c] = Clamp(reflectance[c], 0.f, 1.f);

    // Position: 12 sin-only frequency bands for each scene-normalized axis.
    Float pn[3] = {(ctx.position.x - ctx.sceneBounds.pMin.x) /
                       (ctx.sceneBounds.pMax.x - ctx.sceneBounds.pMin.x),
                   (ctx.position.y - ctx.sceneBounds.pMin.y) /
                       (ctx.sceneBounds.pMax.y - ctx.sceneBounds.pMin.y),
                   (ctx.position.z - ctx.sceneBounds.pMin.z) /
                       (ctx.sceneBounds.pMax.z - ctx.sceneBounds.pMin.z)};
    constexpr int nPosFreqs = 12;
    for (int axis = 0; axis < 3; ++axis)
        for (int d = 0; d < nPosFreqs; ++d)
            out.inputs[axis * nPosFreqs + d] = std::sin(Float(1 << d) * pn[axis]);

    out.inputs[36] = std::acos(Clamp(ctx.wo.z, -1.f, 1.f)) * InvPi;
    out.inputs[37] = (std::atan2(ctx.wo.y, ctx.wo.x) + Pi) * Inv2Pi;
    out.inputs[38] = std::acos(Clamp(ctx.shadingNormal.z, -1.f, 1.f)) * InvPi;
    out.inputs[39] = (std::atan2(ctx.shadingNormal.y, ctx.shadingNormal.x) + Pi) * Inv2Pi;
    out.inputs[40] = 1.f - std::exp(-ctx.bsdf.Roughness());

    // Film's spectral-to-RGB estimator can overshoot even for reflectance;
    // preserve the original clamping and stable grey dielectric treatment.
    RGB alphaRGB = ctx.film.ToOutputRGB(alpha, ctx.lambda);
    out.inputs[41] = Clamp(float(alphaRGB.r), 0.f, 1.f);
    out.inputs[42] = Clamp(float(alphaRGB.g), 0.f, 1.f);
    out.inputs[43] = Clamp(float(alphaRGB.b), 0.f, 1.f);
    RGB betaRGB;
    if (ctx.bxdf.CastOrNullptr<DielectricBxDF>()) {
        Float f0 = beta[0];
        betaRGB = RGB(f0, f0, f0);
    } else {
        betaRGB = ctx.film.ToOutputRGB(beta, ctx.lambda);
    }
    out.inputs[44] = Clamp(float(betaRGB.r), 0.f, 1.f);
    out.inputs[45] = Clamp(float(betaRGB.g), 0.f, 1.f);
    out.inputs[46] = Clamp(float(betaRGB.b), 0.f, 1.f);

    for (int c = 0; c < NSpectrumSamples; ++c)
        out.inputs[47 + c] = (ctx.lambda[c] - Lambda_min) / (Lambda_max - Lambda_min);

    SampledSpectrum yBar = Spectra::Y().Sample(ctx.lambda);
    SampledSpectrum weight =
        SafeDiv(yBar, ctx.lambda.PDF()) / (NSpectrumSamples * CIE_Y_integral);
    for (int c = 0; c < NSpectrumSamples; ++c)
        out.channelWeight[c] = weight[c];

    out.inputs[47 + NSpectrumSamples] = 1.f;
    out.inputs[48 + NSpectrumSamples] = 1.f;
}

}  // namespace pbrt::nrc