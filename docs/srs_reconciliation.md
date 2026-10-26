# SRS reconciliation record

**Requirements baseline:** *RLVR-TestGen Software Requirements Specification*, draft v0.1 (`RLVR-TestGen-SRS (1).docx`).
**Recorded:** 26–27 October 2026, during the autonomous completion run.

The SRS has **not** been edited. It is a draft awaiting supervisor sign-off (acceptance criterion A1), and changing requirements to fit the implementation would hide the deviations below. This file records, for every place where the implementation and the SRS differ:

- what the SRS says;
- what the code does;
- why;
- what a v0.2 of the SRS should say if the student and guide accept the deviation.

## Decisions taken in favour of the SRS (code changed)

| Topic | SRS | Before | Now |
| ----- | --- | ------ | --- |
| Mutation operators | Appendix A, families ROR, AOR, CRP, BND, CND, SDL | A different six-operator set (return-value replacement, no SDL, no `and`→`or`, no `%`, boundary shift on every integer) | Catalogue v1 = Appendix A exactly. The old set is kept as catalogue v0 for reproducibility (`metrics/operators.py`) |
| Equivalence detection | Four cheap criteria (FR-MU-06) | Identical source only | All four: identical unparse, discarded-value literal, constant-folded arithmetic, no-effect statement removal |
| Mutant cache | Keyed by digest, catalogue and maximum (FR-MU-07) | None | `MutantCache` |
| Open-file cap | 256 (Appendix B, FR-SX-03) | None | RLIMIT_NOFILE 256 |
| Adversarial sandbox corpus | Eight cases (FR-SX-10) | Four of the eight | All eight |
| Code-block extraction | FR-SA-01 | None | `metrics/extraction.py` |
| Seven structural detections | FR-SA-04 | Partial | All seven, AST-only |
| Coverage during the execution run | FR-CV-01 | Separate container | Same run, same container (`metrics/combined.py`) |
| Reference failure stops mutation | FR-EP-04 | Mutants evaluated anyway | Runner stops after a failing reference |
| Provenance and licence | FR-CR-06 | Not recorded | Recorded per task |
| Cross-split deduplication | FR-CR-03 | Not done | Done (9 MBPP duplicates removed) |
| Corpus version and split digests | FR-CR-08 | Not recorded | `docs/corpus_manifest.json` |
| Baseline labels | Appendix C: B4 = coverage ablation, B5 = classical generator | ADR-005: B4 = Pynguin | SRS labels used everywhere; ADR-005 updated |
| Guide | Dr. Dileep Kumar Singh (title page, certificate) | Deck title slide: "Mr. Rahul Khajuria" | Deck corrected to the SRS name. **This is an assumption, recorded here; confirm with the department.** |
| Schedule | Two academic stages (Stage I 9 weeks, Stage II 12 weeks) | 30-day plan, expired 13 Sep 2026 | The SRS stages govern; the 30-day plan is historical |

## Deviations kept on purpose (proposed SRS v0.2 wording)

1. **FR-MS-05, timeouts.** The SRS lets a timed-out mutant count as *killed* when the reference ran well inside the cap. The implementation never counts a timeout as a kill; it is always indeterminate and excluded. A suite that asserts nothing also "detects" a non-terminating mutant, so the SRS rule would credit hollow suites, which is the exact failure this project exists to prevent.
   - *Proposed v0.2:* "A mutant that terminates by resource cap shall be recorded as indeterminate and excluded from both counts."
2. **FR-MS-02, import failure.** A mutant that breaks the module on import is excluded ("broken"), not counted as killed, for the same reason as item 1.
3. **Length unit.** FR-RI-04 and Appendix B give a 600-*token* threshold without naming a tokenizer. The implementation counts Python lexical tokens (stdlib `tokenize`). That is exact and needs no model, and the unit is recorded in the reward configuration. Moving to model subword tokens is a configuration change.
4. **CPU-time and process caps.** Appendix B lists `cpu_seconds: 10` and `max_processes: 32`. The implementation caps processes at 64 and bounds time by wall clock on a single CPU, through GNU `timeout` plus a host backstop and a per-run timeout in the in-container parent. A CPU-seconds rlimit was not added: a container already gets one CPU, and the wall-clock limit is the binding one. Recorded as a known difference.
5. **FR-SW-06, relational store.** The SRS asks for a relational store with transactional integrity plus newline-delimited records. The implementation keeps append-only `records.jsonl`, `manifest.json` and `summary.json` per run, and never rewrites a record (FR-EV-10). A SQLite store is not implemented.
6. **FR-SW-07 and FR-SW-04, tracking service and model registry revision.** No Weights & Biases integration. Runs record locally. The GGUF model is identified by its SHA-256 in each run manifest, not by a registry revision.
7. **FR-UI-01, single CLI entry point.** Each function has its own script in `scripts/`. A single `rlvr` command with subcommands is not implemented.
8. **NFR-PF-01, latency target** (2 s median, 5 s p95). Measured values are in `docs/reward_performance.md`. Whether the target is met is reported there as measured, not assumed.
9. **FR-BL-01, baselines on every task.** B0 and B1 were run as seeded **pilots**: 8 tasks per split, 5 samples per task, on the laptop CPU. A full run is the same command with `tasks_per_split: null` and was not completed: the CPU generates about 15 tokens/s.
10. **FR-EV-07, protocol freeze.** **Not frozen.** Its prerequisites are still open: full-split baselines, student review of the real split, and supervisor sign-off of the SRS. Freezing now would record a protocol nobody has approved.
11. **Real split curation.** `docs/curating_real_functions.md` says the student should hand-pick the functions. They were selected by the AI assistant during this run, copied verbatim with provenance, and marked pending the student's review on every record. Their reference tests were written for this project, not taken from the packages.
12. **Measurement-isolation findings, not in the SRS.** Two attacks on the measurement itself were found: report forgery and killing the runner. They led to fork isolation (`metrics/isolation.py`). The SRS adversarial catalogue (Appendix E) should gain these as attacks 13 and 14, plus attack 15 (implementation introspection).

## Still open for the student and guide

- **Supervisor sign-off of the SRS (A1).** Not obtained. No approval is implied by anything in this repository.
- **Zeroing the mutation term** when `reference_copy` or `target_introspection` fires (`docs/reward_audit.md`). Not applied.
- **Whether to keep the AI-selected real split** or replace part of it by hand.
