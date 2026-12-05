# pbrt-v4 Architecture Documentation

## System Overview

pbrt-v4 is a **physically based renderer** supporting CPU and GPU execution paths. The architecture follows **separation of construction from use** — scene parsing, material/texture creation, and acceleration structure building happen upfront; rendering is a pure function over the prepared data.

```
┌─────────────────────────────────────────────────────────────────┐
│                        pbrt-v4 Executable                        │
├─────────────────────────────────────────────────────────────────┤
│  Scene Parsing (parser.cpp) → BasicScene                        │
│                         ↓                                        │
│  Scene Creation (scene.cpp) → Media, Textures, Lights, Materials │
│                         ↓                                        │
│  Aggregate Construction (CPUAggregate / OptiXAggregate)         │
│                         ↓                                        │
│  ┌─────────────────────┬─────────────────────────────────────┐  │
│  │  CPU Integrators    │  Wavefront Integrator               │  │
│  │  (cpu/integrators)  │  (wavefront/integrator)             │  │
│  │                     │         ↓                            │  │
│  │                     │  ┌─────────────────────────────┐    │  │
│  │                     │  │  NRC Module (optional)      │    │  │
│  │                     │  │  (nrc/*)                    │    │  │
│  │                     │  └─────────────────────────────┘    │  │
│  └─────────────────────┴─────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Module Responsibilities

### `src/pbrt/base/`
**Core domain types** — no rendering logic, just data structures and interfaces.
- `BxDF` — Bidirectional scattering distribution functions (diffuse, dielectric, conductor, etc.)
- `Camera`, `Film`, `Filter` — Imaging pipeline
- `Light`, `LightSampler` — Emission and importance sampling
- `Material` — Surface properties → BxDF factory
- `Medium`, `PhaseFunction` — Volumetric scattering
- `Sampler` — Sample generation (stratified, Sobol, PMJ, etc.)

### `src/pbrt/cpu/`
**Classic recursive path tracers** — single-ray, depth-first execution.
- `CPUAggregate` — BVH on CPU
- `PathIntegrator`, `VolPathIntegrator` — Recursive ray tracing

### `src/pbrt/wavefront/`
**Batch-oriented path tracer** — designed for GPU (but runs on CPU too).
- **Work queues**: `RayQueue`, `MaterialEvalQueue`, `ShadowRayQueue`, etc.
- **WavefrontPathIntegrator** — Main loop: generate rays → intersect → evaluate → repeat
- **SOA data layout**: `SOA<PixelSampleState>` for coalesced GPU memory access
- **Tagged pointer dispatch**: `ForEachType()` over `Material::Types()` for BSDF eval

### `src/pbrt/gpu/`
**GPU acceleration structures & utilities** (OptiX + CUDA).
- `OptiXAggregate` — Hardware ray tracing via OptiX
- `CUDATrackedMemoryResource` — Managed memory with allocation tracking
- `denoiser.cpp`, `scaler.cpp` — OptiX post-processing

### `src/pbrt/util/`
**Shared infrastructure** — no rendering knowledge.
- `parallel.cpp` — `ParallelFor`, `GPUParallelFor` abstractions
- `spectrum.cpp` — `SampledSpectrum`, `RGB`, color space conversions
- `memory.cpp` — `pstd::pmr::memory_resource` implementations
- `vecmath.cpp`, `transform.cpp` — Math primitives
- `stats.cpp` — Performance counters

### `src/pbrt/nrc/` (NEW — Neural Radiance Cache)
**Neural radiance caching** using tiny-cuda-nn (TCNN).
```
nrc/
├── nrc.h/cu                    # NeuralRadianceCache — TCNN wrapper (Pimpl)
├── nrc_config.h                # Embedded default JSON config (constexpr)
├── nrc_feature_extractor.h/cu  # Extract 53 spectral features and reflectance/weights at BSDF hits
└── nrc_integrator_hooks.h/cpp  # Reset, render inference, training-tile adaptation, EXR output
```

**Data Flow:**
```
Wavefront Integrator (per scanline pass)
         │
         ├─→ EvaluateMaterialsAndBSDFs()
         │        │
         │        └─→ nrc::ExtractFeatures()  [writes input, reflectance and weight rows]
         │
         ├─→ nrc::InferenceForRenderPaths() → pixelSampleState.L
         ├─→ UpdateFilm()
         └─→ NRCTrainingSuffixFinish() → NRCAccumulateTrainingRecords()

After all scanline bands: NRCTrainAccumulatedRecords() → nrc::UpdateTrainingTile()
```

Phase 4 is incremental: allocation, training-suffix processing and sample-wide
training still reside in `wavefront/integrator.cpp`; the proposed single-member
`NRCIntegratorHooks` design below is a target, not the current implementation.

---

## Key Design Patterns

### 1. Tagged Pointers (Runtime Polymorphism)
```cpp
// Materials, BxDFs, Lights, Textures, etc. use TaggedPointer
using Material = TaggedPointer<DiffuseMaterial, ConductorMaterial, ...>;
```
- **Zero overhead** vs virtual dispatch (single integer tag + union)
- **Exhaustive switching**: `ForEachType()` guarantees all cases handled
- **CPU/GPU compatible**: No vtables, works in device code

### 2. Structure of Arrays (SOA)
```cpp
SOA<PixelSampleState> pixelSampleState(maxQueueSize, alloc);
// Access: pixelSampleState.L[i]  (contiguous array of SampledSpectrum)
```
- **GPU coalesced access** — adjacent threads read adjacent memory
- **Allocator-aware** — uses `pstd::pmr::polymorphic_allocator`

### 3. Managed Memory Resource
```cpp
CUDATrackedMemoryResource mr(deviceAllocator, hostAllocator);
WavefrontPathIntegrator integrator(&mr, scene);
```
- **Unified allocation tracking** across CPU/GPU
- **Prefetch control** — `mr->PrefetchToGPU()` before render

### 4. Pimpl for External Dependencies (NRC)
```cpp
// nrc.h — public API only
class NeuralRadianceCache {
    struct Impl;
    Impl *impl;  // Hides TCNN types
    ...
};

// nrc.cu — implementation details
struct NeuralRadianceCache::Impl {
    tcnn::TrainableModel model;
    cudaStream_t stream;
    ...
};
```
- **Compile-time isolation** — `wavefront/` doesn't need TCNN headers
- **ABI stability** — change TCNN version without recompiling dependents

---

## NRC Integration Points (Minimal Surface Area)

The wavefront integrator touches NRC in **exactly 4 places**:

| Location | Call | Purpose |
|----------|------|---------|
| Constructor | `nrcHooks.Initialize()` | Allocate buffers, create cache |
| `GenerateRaySamples` (depth 0) | `nrcHooks.CaptureFeatures()` | Fill `nrcInputs` + `nrcValid` |
| `UpdateFilm` | `nrcHooks.CaptureTargets()` | Fill `nrcTargets` (radiance) |
| End of scanline pass | `nrcHooks.TrainAndInfer()` | Train + inference step |
| End of render | `nrcHooks.Finalize()` | Final sweep + EXR dump |

**No other NRC code in `integrator.cpp/h` or `surfscatter.cpp`**.

---

## Build Configurations

| Config | Defines | Use Case |
|--------|---------|----------|
| CPU only | (default) | Development, testing |
| GPU | `PBRT_BUILD_GPU_RENDERER=ON` + OptiX | Production rendering |
| NRC | `PBRT_BUILD_NRC=ON` (requires GPU) | Neural caching research |
| Double precision | `PBRT_FLOAT_AS_DOUBLE=ON` | Numerical validation |

---

## Testing Strategy

- **Unit tests**: `pbrt_test` (GoogleTest) — math, spectrum, sampling, parser, etc.
- **Integration tests**: Render reference scenes (`pbrt scene.pbrt`), compare EXR output
- **NRC tests**: `nrc_test.cpp` — feature extraction round-trip, training loss decrease, inference bounds

---

## Extension Points (Adding New Features)

| Want to add... | Where |
|----------------|-------|
| New BxDF type | `bxdfs.h/.cpp` + `Material::Types()` + `ForEachType` dispatch |
| New integrator | `cpu/integrators.cpp` OR `wavefront/integrator.cpp` |
| New light type | `lights.h/.cpp` + `LightSampler` |
| New texture type | `textures.h/.cpp` + `TextureEvaluator` |
| New NRC feature | `nrc_feature_extractor.cu` (update `kNRCInputDims` and layout) |
| New NRC config | `nrc_config.h` (edit embedded JSON) |

---

## Anti-Patterns to Avoid

| ❌ Don't | ✅ Do |
|----------|-------|
| Put NRC logic in `surfscatter.cpp` | Call `nrc::ExtractFeatures()` from there |
| Add `#include <tiny-cuda-nn/...>` to wavefront headers | Keep TCNN only in `nrc/` implementation |
| Use `virtual` in hot paths | Use `TaggedPointer` + `ForEachType` |
| Return raw pointers from factories | Return `TaggedPointer` or `pstd::optional` |
| Mix CPU/GPU code without `#ifdef` | Isolate with `PBRT_CPU_GPU` / `PBRT_IS_GPU_CODE` |
| Hardcode config file paths | Use `Options->nrcConfigFile` (empty = embedded default) |