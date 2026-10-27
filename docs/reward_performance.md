# Reward latency (SRS FR-RW-08, NFR-PF-01, NFR-PF-02, NFR-PF-05)

**Measured:** 26–27 October 2026 on the development laptop: Windows 10, 4 cores, 8 GB, Docker Desktop 29.3.1 on WSL2 with the VM capped at 3 GB. No other workload was running.
**Reproduce:** `uv run python scripts/profile_reward.py --tasks 200 --warm 50 --json docs/evidence/reward_latency.json`
**Evidence:** [`evidence/reward_latency.json`](evidence/reward_latency.json). It includes all 250 individual rows.
**Reward configuration digest:** `44fbfd3b559f…`, the default config at measurement time. The config gained the `target_introspection` criterion later; that adds one static check and does not change execution cost.

## Method

- **Tasks:** 200 MBPP training tasks, chosen by seeded hash ranking. That is the population the reward sees during optimisation and the sample size NFR-PF-01 requires.
- **Candidate:** each task's own reference suite. It passes on the reference, so **all 200 computations took the full path**: structural analysis, one container, the reference run under coverage, and every mutant. This is the most expensive path a training completion can take; a malformed completion short-circuits in milliseconds.
- **Cache:** pass 1 used a cold mutant cache; pass 2 repeated 50 tasks with the cache warm.
- **Mutant counts:** mean 8.7 mutants per task, median 6, p95 and maximum 20 (the cap).

## Results (full path, one sequential worker)

| Stage | Median | Mean | p95 |
| ----- | -----: | ---: | --: |
| **Total reward** | **3.87 s** | **5.65 s** | **15.74 s** |
| Structural analysis (extraction, cap, inventory) | 8 ms | 9 ms | 15 ms |
| Mutant-set derivation, cold cache | 16 ms | 38 ms | 141 ms |
| Container, all measurement inside | 3.84 s | 5.60 s | 15.67 s |
| … reference run under coverage | 0.60 s | 0.63 s | 0.95 s |
| … all mutants (forked children) | 1.10 s | 2.93 s | 13.31 s |
| … fixed overhead (container lifecycle, interpreter, pytest import) | 1.95 s | 2.04 s | — |

**Where the tail comes from.** The five slowest tasks (`mbpp/179`, `876`, `855`, `302`, `543`) took 21–45 s. Almost all of that was mutant runs, which hit the 5 s per-mutant timeout: mutants that never terminate, such as a loop condition negated. The timeouts are correct behaviour (the mutant is indeterminate), but each one costs its full 5 s.

### Mutant cache (FR-MU-07, NFR-PF-02)

| | Median | p95 | NFR-PF-02 target | Met? |
| - | -----: | --: | ---------------- | ---- |
| Derivation, uncached (standalone) | 7 ms | 77 ms | ≤ 500 ms p95 | **Yes** |
| Retrieval, cached | 0.19 ms | 0.65 ms | ≤ 10 ms p95 | **Yes** |

A warm cache brings derivation to 0.47 ms (median), but total reward time barely moves: 3.79 s warm against 3.87 s cold. **The cache removes a cost that was already small.** Container overhead and mutant execution dominate.

## Against the SRS targets

| Requirement | Target | Measured | Status |
| ----------- | ------ | -------- | ------ |
| NFR-PF-01 | 2 s median, 5 s p95, ≥ 200 tasks | 3.87 s median, 15.74 s p95 | **NOT MET** |
| NFR-PF-02 | Derivation ≤ 500 ms p95; cached ≤ 10 ms p95 | 77 ms; 0.65 ms | **Met** |
| NFR-PF-03 | Structural analysis ≤ 50 ms p95 | 15 ms | **Met** |
| NFR-PF-05 | Projected run ≤ 20 h | See projection below | **Met at the mean, not at p95** |

## Projection to 10,000 reward computations

*This is arithmetic on the measured values, not a measurement:* measured seconds × 10,000 ÷ 3600, one sequential worker, with every completion assumed to take the full path.

| At | Projected hours |
| -- | --------------: |
| Median (3.87 s) | 10.7 h |
| Mean (5.65 s) | **15.7 h** (the honest expected value: the mean includes the tail) |
| p95 (15.74 s) | 43.7 h (an upper bound, if every reward were a tail case) |

Against the project's decision gates:

| Gate | Threshold | This measurement |
| ---- | --------- | ---------------- |
| Per-reward | about 10 s | Under it at the median and mean |
| Projected run | about 20 h | 15.7 h at the mean: inside it, but uncomfortably close |
| Feasibility | about 60 s | Far below it |

**The decision is proceed, with optimisation listed as the first training-phase task** (`docs/tech_debt.md`, item 2). Two things move these numbers in opposite directions, so neither is folded into the projection:

- **Optimistic:** real training completions are often malformed early on and short-circuit in milliseconds.
- **Pessimistic:** model-written suites may be longer than reference suites.

## Optimisations, in expected order of impact (status updated 27 Oct 2026)

1. **Parallel reward workers.** Implemented (`eval/batch.ScoringPool`): spawned processes with one sandbox user each, used by evaluation scoring and by GRPO (`reward_workers: 4`). It is tested to give exactly the sequential results; the throughput gain on a training host has not been measured.
2. **Overlap scoring with GPU generation** (FR-GR-10). On a training host the CPU otherwise idles while the GPU samples.
3. **Lower the per-mutant timeout.** It is set at 5 s, while a reference run takes about 0.6 s. A cap of 2× to 3× the reference time would cut the tail; FR-MS-05 already relates the cap to the reference time.
4. **Run the verifier on native Linux.** Done on Kaggle; see below.

## Re-measurement on Kaggle (27 Oct 2026): process sandbox

Free Kaggle CPU kernel, 4 cores. Same profiler: 60 MBPP tasks, full path, cold cache, one sequential worker. Evidence is in `evidence/kaggle/`.

| Host and sandbox | Median | Mean | p95 | 10,000 rewards at the mean, one worker |
| ---------------- | -----: | ---: | --: | -------------------------------------: |
| Laptop, Docker (above) | 3.87 s | 5.65 s | 15.7 s | 15.7 h |
| Kaggle, process sandbox, host interpreter (`sandbox_check/`) | 9.23 s | 13.86 s | 35.1 s | 38.5 h |
| Kaggle, process sandbox, **clean venv** (`sandbox_check_venv/`) | **0.92 s** | 2.71 s | 12.0 s | **7.5 h** |

The host-interpreter run was slow because every sandboxed pytest run loaded Kaggle's very large Python environment and its pytest plugins. The fix (`30c3b60`, `7d64c87`) runs the sandbox in a venv holding only pytest + coverage, as the Docker image does, with plugin autoload off.

**The NFR-PF-01 target, a 2 s median, is met on Kaggle with the process sandbox.** This is degraded isolation (ADR-007): a different isolation model, not the same sandbox made faster. The tail is still mutant timeouts, so optimisation 3 remains open.
