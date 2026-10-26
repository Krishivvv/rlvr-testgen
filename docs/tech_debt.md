# Technical debt, ranked by risk to the next phase (training)

Reviewed 26–27 October 2026 after the completion run. "Risk" means risk that the item corrupts or blocks GRPO training or a reported result.

## High

| # | Item | Why it matters | Suggested fix |
| -: | ---- | -------------- | ------------- |
| 1 | `training/grpo.py::train` has never been executed | Integration defects surface only on a GPU, on quota | Run `configs/training/grpo_b3.yaml` with `smoke: true` on Kaggle before anything else (`docs/training_runbook.md`) |
| 2 | Reward latency, at about 5–7 s per full-path reward on this laptop (`docs/reward_performance.md`) | Above the NFR-PF-01 target, so a 10,000-reward run is tens of hours if sequential | Parallel reward workers (independent containers); run the verifier on Linux; overlap with GPU generation (FR-GR-10) |
| 3 | No relational experiment store (FR-SW-06) | Large runs are only JSONL; querying and append-only enforcement are by convention | SQLite store with insert-only tables, written by `eval/harness.py` |
| 4 | AI-selected real split pending student review | Out-of-distribution claims rest on it | Student review; replace or confirm each function |

## Medium

| # | Item | Suggested fix |
| -: | ---- | ------------- |
| 5 | A child process can lie about reference counts and coverage (reward audit, residual 4) | Collect coverage out of process: run `coverage` in the parent via `sys.settrace` on the child, or use pytest's JSON report from a separate uid |
| 6 | No single `rlvr` CLI (FR-UI-01) | Thin `argparse` dispatcher over the scripts |
| 7 | Execution and coverage standalone runners (`metrics/execution.py`, `coverage.py`) still run the suite in-process | Only the reward path (`metrics/combined.py`) and mutation scoring use fork isolation. Port the two standalone runners to `isolation.py` for consistency |
| 8 | No W&B or other tracking integration (FR-SW-07) | Optional: buffer metrics locally, upload when reachable |
| 9 | `TransformersGenerator` untested (no GPU) | Test on Kaggle during the SFT smoke run |

## Low

| # | Item |
| -: | ---- |
| 10 | Lexical-token length unit; switch to model tokens when a tokenizer is in the environment |
| 11 | The harness re-reads `records.jsonl` per task to print progress (quadratic on very large runs) |
| 12 | Five timestamped deck backups in the project root; consolidate into one archive folder after the presentation |
