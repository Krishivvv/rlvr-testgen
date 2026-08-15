# Sandbox performance

Day 2 measurement of `SandboxExecutor`. This is the throughput floor for the
whole project: GRPO performs roughly 10,000 reward computations per training
run, and each one needs at least one sandbox invocation.

Measured 2026-08-15 on Windows 10 (19045), Docker Desktop 29.3.1 via the WSL2
backend, 8 GB host, WSL2 VM capped at 3 GB. Python 3.11.15.

Regenerate with:

```bash
uv run python scripts/benchmark_sandbox.py -n 25
```

## Warm invocation latency

Trivial single-test suite, so this measures harness overhead rather than test
execution. n = 24 after discarding the first.

| Metric | Value |
| ------ | ----- |
| Mean | **2130 ms** |
| Median | 2121 ms |
| p95 | 2336 ms |
| First invocation after build | 2134 ms |
| Image build (cached) | 0.1 s |

The first invocation is indistinguishable from steady state, which confirms the
image is genuinely reused — there is no per-call build cost.

## Where the time goes

Per-phase means over 8 invocations:

| Phase | Mean | Share |
| ----- | ---- | ----- |
| `containers.create` | 233 ms | 11.0% |
| `put_archive` | 106 ms | 5.0% |
| `container.start` | 393 ms | 18.6% |
| `container.wait` (in-container runtime) | **1233 ms** | **58.3%** |
| logs + state read | 92 ms | 4.3% |
| `remove` | 58 ms | 2.7% |
| Total | 2115 ms | |

Split differently:

- **Docker lifecycle overhead: ~880 ms** (create + archive + start + logs + remove)
- **In-container runtime: ~1230 ms**
- **Actual test execution: ~0 ms** (pytest reports `1 passed in 0.00s`)

Two control measurements isolate the in-container cost:

| Command | Total invocation |
| ------- | ---------------- |
| `python -c pass` | 1027 ms |
| `python -m pytest` | 2329 ms |

So bare Python startup inside the container is ~145 ms, and **pytest's import
and collection cost is ~1.1 s** — the single largest component of a call.

Disabling plugin autoloading does not help: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`
measured 855 ms against a 844 ms baseline, i.e. no effect. The image installs
only pytest and coverage, so there are no third-party plugins to skip. This
cost is intrinsic to starting pytest.

## What this means for training feasibility

Against the Day 8 go/no-go table, 2.1 s per invocation sits in the "feasible"
band — but only if a reward computation needs *one* invocation. It will not.
A naive composite reward needs at least three (pass-on-correct, coverage,
mutation scoring), and unbatched mutation scoring needs one per mutant:

| Strategy | Invocations per reward | 10,000 rewards |
| -------- | ---------------------- | -------------- |
| Naive, one call per mutant (20 mutants) | ~22 | ~13 days — **infeasible** |
| Batched mutants, separate metric calls | ~3 | ~17.7 hours — marginal |
| Fully batched into one container | ~1 | ~5.9 hours — feasible |

The conclusion is that **batching is not an optimization, it is a requirement**,
and it has to be designed in rather than retrofitted. Both fixed costs — the
~880 ms Docker lifecycle and the ~1.1 s pytest startup — are paid *per
container*, not per test. Running the reference implementation and all mutants
inside a single container amortizes both across ~21 test runs.

This is why `execute()` takes `source_files: dict[str, str]` rather than a
single file: the interface is shaped for Day 5 to write N mutant modules plus
one test module and invoke pytest once.

### Options if that is still not enough (Day 8)

In rough order of expected impact:

1. **Cache mutant sets per function.** They never change once computed.
2. **Parallelise across CPU cores.** Invocations are independent; the 880 ms
   Docker overhead is largely daemon round-trip latency, not CPU, so it
   parallelises well.
3. **Reduce `max_mutants`** from 20 to 10.
4. **Reuse a warm container across calls.** Rejected for now: it leaks state
   between untrusted programs and would undermine ADR-003. Only reconsider
   with a measured need and a written justification.

A note on the platform: this is Docker Desktop on WSL2, where container
create/start is materially slower than native Linux. If Week 3 training moves
reward computation to a Linux host, expect the ~880 ms lifecycle component to
drop substantially. That figure should be re-measured there rather than assumed.

## Cleanup verification

After the full adversarial suite plus 25 benchmark invocations:

```
docker ps -a      -> 0 containers
docker volume ls  -> 0 volumes
```

The timeout path is verified explicitly by
`test_no_orphaned_containers_after_a_timeout`, which is the path that leaks if
`finally` handling is wrong.
