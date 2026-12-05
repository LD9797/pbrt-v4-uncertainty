# AGENTS.md — pbrt-v4 Development Guidelines

This file defines how AI agents (and humans) should work with the pbrt-v4 codebase. Follow these rules strictly.

---

## Architecture Overview

pbrt-v4 is a **physically based renderer** with three execution backends:

```
src/pbrt/
├── base/           # Core types: BxDF, Camera, Film, Filter, Light, Sampler, etc.
├── cpu/            # CPU path tracer (classic recursive integrators)
├── wavefront/      # Wavefront path tracer (GPU-friendly, batch-oriented)
├── gpu/            # OptiX/CUDA acceleration structures & kernels
├── util/           # Shared utilities (math, parallel, spectrum, memory, etc.)
├── nrc/            # Neural Radiance Cache (tiny-cuda-nn integration) — NEW MODULE
└── cmd/            # Command-line tools (pbrt, imgtool, pspec, etc.)
```

**Key architectural principles:**
- **Separation of concerns**: Each backend (cpu, wavefront, gpu) is independent
- **SOA (Structure of Arrays)**: Wavefront uses `SOA<T>` for GPU-friendly memory layout
- **Tagged pointers**: Runtime polymorphism without virtual dispatch overhead
- **Managed memory**: `pstd::pmr::memory_resource` for allocation tracking

---

## Coding Conventions

### 1. Naming (from clean-code-skill)
- **Types**: `PascalCase` (`WavefrontPathIntegrator`, `NeuralRadianceCache`)
- **Functions/Methods**: `camelCase` (`Render()`, `ExtractFeatures()`)
- **Variables**: `camelCase` (`maxDepth`, `nrcBatchSize`)
- **Constants**: `kPascalCase` (`kNRCInputDims`, `kNRCOutputDims`)
- **Template params**: `PascalCase` (`ConcreteMaterial`, `TextureEvaluator`)
- **Namespaces**: `lowercase` (`pbrt`, `pbrt::nrc`, `pbrt::wavefront`)

### 2. File Organization
- **One class per file** (usually `.h` + `.cpp` pair)
- **Headers self-contained**: include what you use, forward-declare when possible
- **Implementation in `.cpp`**, not in headers (except templates)
- **Module isolation**: `nrc/` code must not leak into `wavefront/` except via explicit hooks

### 3. Function Design (SRP + Clean Code)
- **Small functions**: Do one thing at one level of abstraction
- **Max 3 parameters** (prefer parameter objects / structs)
- **No flag arguments** — split into separate functions
- **Command-Query Separation**: Mutate OR return, never both
- **Early returns** over nested `if` blocks

### 4. Error Handling
- **No raw `nullptr` returns** — use `pstd::optional<T>` or `Expected<T, Error>`
- **No exceptions in hot paths** — `CHECK()`, `DCHECK()`, `LOG_FATAL()` for invariants
- **Wrap third-party APIs** (CUDA, OptiX, tiny-cuda-nn) in RAII wrappers

### 5. Memory Management
- **RAII everywhere** — `std::unique_ptr`, `std::shared_ptr`, custom deleters
- **Allocator-aware**: Pass `Allocator` through call chains for `pstd::vector`, `SOA`
- **CUDA managed memory**: Use `cudaMallocManaged` + `cudaFree` explicitly (no smart ptr yet)
- **GPU/CPU sync points**: `cudaDeviceSynchronize()` only at well-defined boundaries

### 6. Concurrency
- **Isolate GPU code**: `#ifdef PBRT_BUILD_GPU_RENDERER` / `#ifdef PBRT_IS_GPU_CODE`
- **Thread-local allocators**: `ThreadLocal<Allocator>` for parallel phases
- **No shared mutable state** across threads without explicit synchronization

---

## NRC Module Rules (NEW — enforce during cleanup)

| Rule | Rationale |
|------|-----------|
| All NRC code in `src/pbrt/nrc/` | Isolation, testability, clean boundaries |
| Feature extraction in `nrc_feature_extractor.cu` | Decouples from BSDF evaluation logic |
| Integrator hooks in `nrc_integrator_hooks.cpp` | Single integration point in `WavefrontPathIntegrator` |
| Default config embedded as `constexpr` string | No runtime file I/O, reproducible builds |
| Public API only in `nrc.h` | Hide `Impl` details (Pimpl idiom) |
| Unit tests in `nrc_test.cpp` | F.I.R.S.T. principles |

---

## Build System

- **CMake 3.12+**, C++17, CUDA 11+ (for GPU)
- **Options**: `PBRT_BUILD_GPU_RENDERER`, `PBRT_BUILD_NRC`, `PBRT_FLOAT_AS_DOUBLE`
- **Submodules**: `external/tiny-cuda-nn` (for NRC), `external/optix` (for GPU)
- **Run tests**: `./pbrt_test` (unit), `./pbrt` scenes (integration)

---

## Git Workflow

- **Branch**: `feature/<short-name>` or `fix/<issue>`
- **Commits**: Conventional format (`feat:`, `fix:`, `refactor:`, `test:`)
- **PRs**: Small, focused, with passing tests
- **Clean history**: Rebase, don't merge `master` into feature branches

---

## Definition of Done

> "It works (tested) and it's right (clean). Working alone is not done."

- [ ] All unit tests pass (`./pbrt_test`)
- [ ] Code compiles clean (no warnings) on CPU + GPU configs
- [ ] No duplication (DRY)
- [ ] Intent expressed in code (names, structure), not comments
- [ ] New module follows SRP — one reason to change