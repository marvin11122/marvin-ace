# MARVIN ACE v0.1 — first CPU measurements

Environment: execution container, GNU C++ 14.2.0, CMake Release, CPU reference only. This is not the user's GTX 1070 / Xeon T7500 machine.

All runs: five timed repetitions, median reported; deterministic seed; deep numerical reference depth 4096.

| q | epsilon | batch | fixed certified K | adaptive mean K | fixed certified ms | adaptive ms | adaptive / fixed time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.90 | 1e-5 | 50,000 | 133 | 125.01 | 65.88 | 70.81 | 1.075x (slower) |
| 0.80 | 1e-5 | 20,000 | 61 | 56.78 | 13.20 | 16.32 | 1.237x (slower) |
| 0.97 | 1e-5 | 20,000 | 497 | 468.58 | 108.64 | 124.66 | 1.147x (slower) |

Observed max adaptive error vs depth-4096 reference was 8.98e-6, 7.97e-6 and 9.65e-6 respectively. Maximum reported analytic residual bound remained below epsilon in all three runs. Fixed certified depth uses the worst initial residual across the batch and the contraction estimate `q^k * max_delta0 / (1-q) <= epsilon`.

## Interpretation

- Correctness gate: PASS for CPU tests and these three parameter points.
- Algorithmic gate: PASS in the narrow sense that per-item adaptive stopping uses fewer updates than a conservative global fixed depth.
- CPU performance gate: FAIL so far. The adaptive control path is slower than the fair fixed-depth baseline because its per-iteration residual checks cost more than the approximately 6–7% update reduction saves.
- The deliberately oversized 256/512-step baseline is substantially slower, but it is not the correct comparison when a tolerance-based fixed depth is available.
- CUDA performance and CUDA correctness: NOT MEASURED; `nvcc` is unavailable in the build environment.

## Next experiment

1. Add heterogeneous per-task contraction rates and initial residual distributions.
2. Compare global fixed depth, per-task precomputed fixed depths, and residual-adaptive execution.
3. Implement chunked residual checks and squared-norm comparisons to reduce control overhead.
4. Profile CUDA warp divergence; only then test active-item compaction.
5. Run on the GTX 1070 and newer GPU with kernel-only and end-to-end timings separately.

No inference, RL, or production-serving speedup is claimed by these numerical-kernel results.
