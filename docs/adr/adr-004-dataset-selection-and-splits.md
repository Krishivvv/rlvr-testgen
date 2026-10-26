# ADR-004: Datasets — MBPP / HumanEval / out-of-distribution real functions

- **Status:** Accepted; body is a **draft for the student's review**
- **Date:** 2026-08-15 (decision); body drafted 2026-10-26
- **Deciders:** Krishiv Sharma (student). Guide sign-off **outstanding**.
- **Drafted by:** the AI assistant, from `roadmap_week1.md` §0 and Day 3, SRS M1 and Appendix C, and `docs/datasets.md`.

## Context

- **Contamination.** Public benchmarks are almost certainly in the base model's pre-training data (SRS A4), so scores on them mix capability with memory.
- **Training needs volume.** MBPP provides it.
- **Checkpoint selection needs a separate split.** Choosing checkpoints on it means it is no longer a clean test set.

## Alternatives considered

| Option | Verdict |
| ------ | ------- |
| MBPP only | Rejected. Nothing to select checkpoints on and nothing to test generalisation. |
| Adding APPS or CodeContests | Rejected. Competition programs are long, stdin-driven and poor targets for unit tests. |
| Synthetic functions | Rejected. They defeat the out-of-distribution purpose and would be produced by a model. |
| **MBPP (train) / HumanEval (validation) / real functions (test)** | **Chosen.** |

## Decision

Corpus version 1 (`docs/corpus_manifest.json`):

| Split | Source | Count | Role |
| ----- | ------ | ----: | ---- |
| `mbpp` | MBPP | 962 | Training |
| `humaneval` | HumanEval | 164 | Validation |
| `real` | Functions copied verbatim from the CPython 3.11 standard library and `requests` | 47 | Out-of-distribution test (FR-CR-04) |

All three splits are disjoint, every reference was verified by execution in the sandbox, and duplicates were removed by normalised digest. Exact line ranges, versions and licences are recorded per function.

## Consequences

**The validation split is not a clean test set.** It will be used for checkpoint selection. Say so whenever it is reported.

**The real split bounds contamination; it does not remove it** (viva Q11). The standard library and `requests` are themselves very likely in the pre-training data. What the split guarantees is "outside the two benchmarks", not "never seen".

**The real split was selected by the AI assistant** during the autonomous run of 26–27 October 2026, by the criteria in `docs/curating_real_functions.md`. Its reference tests were written for this project, not taken from the packages. Both are marked pending the student's manual review on every record. The plan asks for this curation to be done by hand, so the student should review, replace or confirm each function before the split carries a reported claim.

**Nine duplicate implementations were found inside MBPP itself** and removed (FR-CR-03).
