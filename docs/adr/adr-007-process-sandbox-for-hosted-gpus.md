# ADR-007: Process-level sandbox for Docker-less hosted GPUs

- **Status:** Accepted (implemented 2026-10-27); text is a **draft for the student's review**
- **Date:** 2026-10-27
- **Deciders:** Krishiv Sharma (student). Guide sign-off **outstanding**.
- **Drafted by:** the AI assistant. Supplements ADR-003; it does not replace it.

## Context

ADR-003 runs every piece of model-generated code in a locked-down Docker container. The free GPUs this project can use, Kaggle and Google Colab, do not provide Docker: they are themselves containers, with no daemon and no privileges to start one. Without another boundary, nothing that needs both a GPU and the reward could run there. That covers the full-split baselines, B2 data filtering and every GRPO run.

SRS assumption A1 (§2.5) anticipates this. Where a container runtime cannot be operated, it admits "a degraded isolation mechanism using process-level resource limits", provided the degradation is recorded against every affected result. NFR-PT-04 also requires that the fallback be confined to a single module behind the sandbox interface.

## Alternatives considered

| Option | Verdict |
| ------ | ------- |
| **Process sandbox: rlimits, session, unprivileged user, optional network namespace** | **Chosen.** Needs nothing the hosts lack. Tested against the same attack classes as ADR-003. |
| Generate on the GPU, score everything on the laptop with Docker | Kept for the baselines (`run_eval_batch.py --phase score` runs anywhere), but impossible for GRPO, which needs the reward inside the training loop. |
| gVisor / nsjail / bubblewrap | Need kernel features or privileges the hosts do not grant (user namespaces are often refused). nsjail would also be an unvetted binary download. |
| Run unsandboxed on the GPU host | Rejected: the project rules forbid it, and a generated test can delete files, fork-bomb the session or call the network. |

## Decision

`sandbox/process.py` provides `ProcessExecutor` behind the same `Executor` protocol as `DockerExecutor`. `RLVR_SANDBOX_BACKEND=process` selects it; Docker remains the default. For each run it:

- copies the files into a fresh read-only directory (0444 files, 0555 directory), with a private writable scratch directory as `HOME` and `TMPDIR`;
- starts the child in its own session, with `RLIMIT_AS` (1 GB), `NOFILE` (256), `FSIZE` (64 MB), `CORE` (0) and `CPU` (timeout + 5 s);
- **as root** (Colab and Kaggle run as root): drops to `nobody`, sets `RLIMIT_NPROC` (64), and after the run kills every process of that user, so nothing escapes by `setsid`;
- puts the child in a private network namespace when the host allows `unshare(CLONE_NEWNET)`, and otherwise records that the network is **not** isolated;
- refuses to run at all on Windows, which has none of these mechanisms.

`isolation_report()` states which protections were actually in force. It is saved in every run manifest, every scoring session, `environment.json` on Kaggle, and as `sandbox_backend` on every reward record.

## Consequences

- **Verified in Linux containers as root:**
  - default capabilities: 210 passed; the network test skipped because the host refused the namespace;
  - with `CAP_SYS_ADMIN`: 211 passed, network isolation included.

  The sandbox attack tests, metrics, mutation, reward, adversarial audit and integration suites all ran on this backend (`docs/evidence/process_sandbox/`).
- **Weaker than Docker, by design and on record.** World-readable host files stay readable; the file system is not a separate mount; network isolation depends on the host. Any result scored this way carries `"degraded": true`.
- **Parallel scoring needs one user per worker.** The sweep kills every process of the sandbox user, so workers sharing one user would kill each other's measurements. `eval/batch.py` creates `rlvrsb0..N` as root, and uses fewer workers when it cannot create them.
- Docker stays the reference sandbox for every laptop result. Process-backend results must not be presented as Docker-isolated.
