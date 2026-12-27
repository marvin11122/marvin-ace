# MARVIN ACE research & implementation plan

## Research question
Can an error-certified adaptive execution policy reduce total work while preserving a specified output tolerance, and can a tropical critical-path scheduler improve makespan for heterogeneous dependent tasks?

## Hypotheses
H1: On contractive rotor recurrences, residual-certified stopping reaches the requested tolerance with fewer state updates than a conservative fixed iteration budget.
H2: On heterogeneous DAG workloads, max-plus critical-path estimates plus a measured ready-queue policy reduce makespan relative to FIFO and random scheduling.
H3: CUDA per-item adaptive loops improve useful work per second only when saved iterations exceed divergence, bookkeeping, and memory overhead. This is hardware- and workload-dependent.

## Phase 0 — freeze the baseline
- Preserve `marvin-ga` and tropical-engine α.6 unchanged.
- Record compiler, CUDA toolkit, driver, GPU model, CPU model, clocks, power limit, OS, commit hashes.
- Import rotor convention from `marvin-ga`: (s,e23,e31,e12).
- Establish CPU double-precision reference and existing tropical-engine API adapter.

## Phase 1 — CPU correctness prototype (this archive)
- Implement normalized rotor sandwich, contractive recurrence, certified stopping, fixed-depth baseline.
- Implement max-plus DAG earliest-finish calculation and cycle detection.
- Run deterministic tests and CSV benchmark across q, epsilon, batch size, and rotor angle.

## Phase 2 — CUDA implementation
- Build sm_61-compatible kernels for Pascal; retain generic CUDA path for newer GPUs.
- Compare fixed-depth and per-thread adaptive kernels with identical inputs.
- Measure kernel-only and end-to-end timings separately; report transfer and launch overhead.
- Add active-item compaction only if profiling shows warp divergence dominates.
- Keep all iterative state resident on device; avoid host round-trips inside the iteration loop.

## Phase 3 — tropical scheduler integration
- Convert a task DAG to compact CSR adjacency.
- Compute critical-path priorities using max-plus recurrence.
- Compare FIFO, LPT, critical-path-first, and randomized ready-queue policies.
- Measure makespan, idle time, queue overhead, and fairness under synthetic and replayed workloads.

## Phase 4 — model-adjacent validation
- Use a small open inference workload only after numerical and scheduling kernels pass.
- Candidate integration points: adaptive refinement / iterative solver subroutines, speculative verification queues, RL rollout task scheduling.
- Do not change model outputs or token acceptance logic without exact quality and correctness checks.
- Compare against established runtimes and their default schedulers, not a deliberately weak baseline.

## Benchmark matrix
- CPU: scalar reference; optimized CPU implementation; optionally SSE4.1/AVX2 where supported.
- GPU: fixed CUDA; adaptive CUDA; adaptive + compaction (later).
- Inputs: batch 1, 1k, 64k, 1M; q in {0.5,0.8,0.9,0.97,0.99}; epsilon in {1e-3,1e-5,1e-7}; several rotor angles and random seeds.
- Metrics: updates/item, fraction converged, max error vs deep reference, certified bound, throughput, p50/p95 latency, kernel time, end-to-end time, bytes transferred, energy if measurable.
- Run at least 30 timed repetitions after warmup; report median and p95 plus dispersion. Never compare CPU wall time to GPU kernel-only time.

## Acceptance gates
G0 correctness: rotor norm preservation; CPU/CUDA agreement; adaptive result within tolerance; DAG results match hand-computed cases; cycle detection works.
G1 algorithmic: adaptive update count is lower than fixed budget on at least one predeclared parameter region without violating tolerance.
G2 performance: end-to-end speedup > 1.10x with 95% bootstrap CI above 1.0 on at least one target, and no unexplained regressions hidden by aggregation.
G3 portability: CPU-only build works without CUDA; Pascal sm_61 build works; newer GPU build works.
G4 model relevance: measurable end-to-end improvement on a real inference/rollout workload with unchanged quality criteria. Without G4, claim only a numerical-kernel/scheduler result.

## Risks / kill criteria
- Fixed baseline chosen too weak: include fixed iteration counts and tolerance-matched baselines.
- GPU warp divergence erases savings: test active compaction and CPU scheduling; kill CUDA adaptivity if slower.
- q near 1 makes convergence slow and certificate conservative: publish this boundary, do not tune it away.
- Floating-point error invalidates exact certificate: add interval/roundoff accounting before making formal floating-point guarantees.
- Tropical priority overhead exceeds benefit on small DAGs: report crossover size; retain FIFO fallback.

## v0.1 implementation status
- CPU C++17 reference, adaptive recurrence, fixed baseline, max-plus DAG and LPT helper implemented.
- CPU unit tests pass in the build environment.
- Optional CUDA fixed/adaptive kernels and a CUDA-event benchmark harness are included for local compilation.
- CUDA could not be compiled or executed in the build environment because `nvcc` is not installed; GPU correctness and timings remain unverified.
