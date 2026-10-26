# ADR-003: Execution sandbox — Docker, network-disabled, resource-capped

- **Status:** Accepted; body is a **draft for the student's review**
- **Date:** 2026-08-15 (decision); body drafted 2026-10-26
- **Deciders:** Krishiv Sharma (student). Guide sign-off **outstanding**.
- **Drafted by:** the AI assistant, from `roadmap_week1.md` Day 2, `docs/sandbox_performance.md`, SRS M2, and the audit findings of 26 October 2026.

## Context

Every reward computation executes code a language model wrote: about 10,000 times per training run, on the developer's own laptop (SRS §3.6.4). Some of that code will loop forever, exhaust memory, fork, reach for the network, or, as the audit showed, attack the measurement itself. Running it in-process with `exec()` is never acceptable (FR-SX-07). Even a parse-only import runs top-level statements.

## Alternatives considered

| Option | Verdict |
| ------ | ------- |
| In-process `exec()` | Rejected. No isolation at all. |
| Bare subprocess | Rejected. No limits on network, filesystem or memory. |
| Subprocess with `resource.setrlimit` and `signal.alarm` | Rejected for this machine. POSIX-only: on Windows the `resource` module is absent and `signal.alarm` is unimplemented, so on this laptop it is not weaker isolation but none. Its only use would be inside WSL2 Linux, which Docker already provides. |
| gVisor or Firecracker | Rejected as disproportionate for a capstone on Windows. |
| **Docker** | **Chosen**, with the controls below. |

Controls: `--network=none`, read-only root filesystem, `noexec` tmpfs at `/tmp`, 512 MB memory (no swap), 64 processes, 256 open files, one CPU, all capabilities dropped, `no-new-privileges`, uid 10001, two independent time limits, and explicit cleanup.

## Decision

All model-generated code runs in disposable containers built from `docker/sandbox.Dockerfile`, with the controls above.

Inside the container, every measured pytest run is a **forked child**, isolated from the runner that writes the report (`metrics/isolation.py`, added after audit attack 13).

## Consequences

**Verified on 26 October 2026.** All eight FR-SX-10 adversarial cases are contained, plus the open-file cap; zero containers are left over.

**Cost.** About 2.3 s per container (`docs/sandbox_performance.md`). This is why all measurements for one reward are batched into one container. Docker Desktop on WSL2 is slower than native Linux.

**Two measurement defects were found and fixed** on 26 October 2026: timeouts were counted as kills, and the report could be forged. Both came from running candidate code in the same process as the measuring code. Process isolation, not just container isolation, is part of this decision.

**Accepted limitations.**

- The SRS lists a 10 s CPU-time cap and a 32-process cap (Appendix B). The implementation uses a 64-process cap and wall-clock limits on a single CPU instead. Recorded in `docs/srs_reconciliation.md`.
- A child process can still lie about its own reference-run counts. It cannot obtain a mutation kill (`docs/reward_audit.md`).
