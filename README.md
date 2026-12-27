# MARVIN ACE — Adaptive Algebraic Compute Engine

C++17 CPU reference + optional CUDA prototype. No Python runtime or build step.

## v0.1 scope
1. Cl(3,0) unit-rotor sandwich in the existing `(s,e23,e31,e12)` convention.
2. Contractive rotor recurrence `x[k+1] = q * R(x[k]) + b`.
3. Residual-based stopping with analytic error bound `||x[k]-x*|| <= ||x[k+1]-x[k]||/(1-q)`.
4. Max-plus earliest-finish computation on a weighted DAG, plus LPT ordering for independent jobs.
5. Deterministic CPU benchmark and optional CUDA fixed/adaptive kernels.

This is a research prototype, not a production inference engine. The CUDA backend is an initial kernel library; the current CLI benchmark is CPU-only until CUDA orchestration and GPU timing are added.

## Build CPU reference

```sh
cmake -S . -B build -DACE_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/ace_bench 200000 0.90 1e-5 256
```

## Build with CUDA when nvcc is installed

```sh
cmake -S . -B build-cuda -DACE_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j
```

The CUDA kernels target `sm_61` (GTX 1070) plus generic newer targets. Check local toolkit support before compiling all architectures; if necessary set `-DCMAKE_CUDA_ARCHITECTURES=61`.

## CLI

`ace_bench [batch_size=200000] [q=0.90] [epsilon=1e-5] [fixed_steps=256]`

The fixed result is a finite-depth reference, not an exact solution. Increase `fixed_steps` until the reference itself is converged; compare against the adaptive certificate and the independent deep reference.

## Project lineage

- Rotor coefficient convention and fused sandwich expression are aligned with `marvin11122/marvin-ga`.
- Tropical layer is designed to receive the existing α.6 engine through a small adapter; no source files from that engine are copied or modified here.
- See `docs/MATHEMATICS.md` and `docs/RESEARCH_PLAN.md` before interpreting performance results.

## CUDA benchmark

When CUDA is detected, CMake also builds `ace_cuda_bench`:

```sh
./build-cuda/ace_cuda_bench 1000000 0.90 1e-5 256
```

It reports GPU model, fixed/adaptive kernel time, mean iteration count, convergence count and certificate statistics. This first CUDA benchmark measures kernel execution with CUDA events after warm-up; it does not yet include a CPU/GPU transfer comparison or a deep CPU-vs-GPU output validation. Do not treat it as a final performance claim.
