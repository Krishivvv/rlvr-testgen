# Process sandbox verification (ADR-007)

Run on 27 Oct 2026 in `python:3.11-slim` containers **as root**, the same situation as Colab and Kaggle, with no Docker available inside.

| File | Setting | Result |
| ---- | ------- | ------ |
| `linux_default.txt` | default container capabilities | 210 passed, 2 skipped: the Windows-only test, and the network test (namespace refused, so the network is **not** isolated and the report says so) |
| `linux_sysadmin.txt` | `--cap-add SYS_ADMIN --security-opt seccomp=unconfined` | 211 passed, 1 skipped (Windows-only); network isolation enforced |
| `rehearse_check.txt` | the Kaggle `sandbox-check` kernel, rehearsed locally: dataset tarball mounted at `/kaggle/input`, offline wheels | 212 passed, 3 skipped (Windows-only; network namespace refused; sandbox-user creation, which only runs as non-root) |

| `rehearse_check_venv.txt` | the same rehearsal with the clean sandbox venv and plugin autoload off (`30c3b60`) | 221 passed, 3 skipped; median reward 1.0 s on an otherwise idle laptop |
| `rehearse_check_ecc1a0d.txt` | the same rehearsal with spawned scoring workers, one sandbox user each (`ecc1a0d`) | 230 passed, 3 skipped (median reward 2.3 s while the laptop was also generating) |

The **Kaggle** run of the same suite is in `../kaggle/sandbox_check/`: 214 passed, 3 skipped, at commit `a403ad6`, before the venv change.

Suites: the sandbox attack tests, metrics, mutation, reward, adversarial reward audit, integration, batched evaluation, structure and training, with `RLVR_SANDBOX_BACKEND=process` and `RLVR_REQUIRE_DOCKER=1`, so an unavailable backend is an error, not a skip.

This is local Linux evidence. The run on Kaggle itself is recorded separately once it has executed.
