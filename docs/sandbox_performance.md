# Sandbox performance and safety verification

Day 2 measurement of `SandboxExecutor`. This is the throughput floor for the
whole project: GRPO performs roughly 10,000 reward computations per training
run, and each one needs at least one sandbox invocation.

Measured 2026-08-15 on Windows 10 (19045), Docker Desktop 29.3.1 via the WSL2
backend, 8 GB host, WSL2 VM capped at 3 GB. Python 3.11.15.

Regenerate with:

```bash
uv run python scripts/benchmark_sandbox.py -n 100
```

## Warm invocation latency

Trivial single-test suite, so this measures harness overhead rather than test
execution. n = 99 after discarding the first invocation.

| Metric | Value |
| ------ | ----- |
| Mean | **2323 ms** |
| Median | 2050 ms |
| p95 | **3997 ms** |
| First invocation after build | 3271 ms |
| Image build (cached) | 0.1 s |

**The tail matters more than the mean.** An earlier n=25 run reported mean
2130 ms and p95 2336 ms; at n=100 the p95 nearly doubled to 3997 ms while the
median *fell* to 2050 ms. Mean exceeding median by ~13% confirms a right-skewed
distribution with occasional slow invocations, most likely Docker Desktop /
WSL2 scheduling jitter on a memory-constrained host.

Two consequences:

1. Small samples understate this. Report the median and p95, not the mean alone.
2. Any per-call timeout budget must be set against p95, not the mean. A budget
   tuned to 2.1 s would spuriously time out on roughly 1 call in 20.

## Where the time goes

Per-phase means over 8 invocations (total 2115 ms in that run):

| Phase | Mean | Share |
| ----- | ---- | ----- |
| `containers.create` | 233 ms | 11.0% |
| `put_archive` | 106 ms | 5.0% |
| `container.start` | 393 ms | 18.6% |
| `container.wait` (in-container runtime) | **1233 ms** | **58.3%** |
| logs + state read | 92 ms | 4.3% |
| `remove` | 58 ms | 2.7% |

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
measured 855 ms against an 844 ms baseline, i.e. no effect. The image installs
only pytest and coverage, so there are no third-party plugins to skip. This
cost is intrinsic to starting pytest.

## What this means for training feasibility

At the 2323 ms mean, against the Day 8 go/no-go table:

| Strategy | Invocations per reward | 10,000 rewards |
| -------- | ---------------------- | -------------- |
| Naive, one call per mutant (20 mutants) | ~22 | ~142 h (**5.9 days**) — infeasible |
| Batched mutants, separate metric calls | ~3 | ~19.4 h — marginal |
| Fully batched into one container | ~1 | ~6.5 h — feasible |

**Batching is a requirement, not an optimisation**, and it has to be designed in
rather than retrofitted. Both fixed costs — the ~880 ms Docker lifecycle and the
~1.1 s pytest startup — are paid *per container*, not per test. Running the
reference implementation and all mutants inside a single container amortises
both across ~21 test runs.

This is why `execute()` takes `source_files: dict[str, str]` rather than a
single file: the interface is shaped for Day 5 to write N mutant modules plus
one test module and invoke pytest once.

### Options if that is still not enough (Day 8)

In rough order of expected impact:

1. **Cache mutant sets per function.** They never change once computed.
2. **Parallelise across CPU cores.** Invocations are independent and the Docker
   lifecycle cost is largely daemon round-trip latency rather than CPU, so it
   parallelises well. This should also compress the p95 tail.
3. **Reduce `max_mutants`** from 20 to 10.
4. **Reuse a warm container across calls.** Rejected for now: it leaks state
   between untrusted programs and would undermine ADR-003. Only reconsider with
   a measured need and a written justification.

A note on the platform: this is Docker Desktop on WSL2, where container
create/start is materially slower than native Linux. If Week 3 moves reward
computation to a Linux host, expect the ~880 ms lifecycle component and the
p95 tail to drop substantially. Re-measure there rather than assuming.

## Timeout verification

The timeout is enforced by two independent layers:

- **L1** — GNU `timeout` inside the container, exit 124. Authoritative.
- **L2** — client-side `container.wait(timeout=)` plus an explicit kill. Backstop.

Each was disabled in turn to confirm it is load-bearing rather than decorative.
Target: an infinite loop with a 5 s timeout.

| Configuration | Result | Elapsed |
| ------------- | ------ | ------- |
| Both layers active | `TIMEOUT`, exit **124** | 5.9 s |
| L1 removed | `TIMEOUT` via L2, exit `None` | 21.1 s |
| L1 and L2 both removed | **container still running after 15 s** | unbounded |

Readings:

- L1 works and is fast — exit 124 confirms GNU `timeout` fired, not a kill.
- L2 genuinely catches an L1 failure, at the cost of ~15 s of wasted compute
  (5 s timeout + 5 s kill grace + 10 s client grace). Defence in depth holds.
- With both removed the container runs indefinitely, so
  `test_no_orphaned_containers_after_a_timeout` and
  `test_infinite_loop_hits_the_timeout` would both fail. The tests are
  detecting the mechanism, not passing incidentally.

## Resource limit verification

The gradual memory bomb (10 MB appended per iteration) against a 512 MB cap:

```
status=resource_exceeded  oom_killed=True  exit=137
```

`OOMKilled=True` from container state is the evidence, and it is what
distinguishes this from a timeout — exit 137 alone cannot, since it is shared
with `docker kill`.

**Caveat on the `docker stats` sampling.** A sampler polling every 150 ms
captured only **one** sample before the container died, reading 22 MiB against
a 512 MiB limit. That is where the sampler happened to catch it, *not* an
observed peak, and it should not be cited as evidence that usage stayed under
the cap. The cgroup limit is proven by the OOM kill itself; getting a real
peak-usage curve would need either cgroup memory.peak read from inside the
container or a much faster sampler.

## Cleanup verification

After the full adversarial suite, 100 benchmark invocations, and the sabotage
experiments:

```
docker ps -a      -> 0 containers
docker volume ls  -> 0 volumes
```

Anonymous volumes are reclaimed by `remove(v=True)`; `reap_orphans()` sweeps
anything left by a crashed run via the `com.rlvr-testgen.sandbox` label.
