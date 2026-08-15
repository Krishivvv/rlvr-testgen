# ADR-004: Datasets — MBPP / HumanEval / hand-curated real functions

- **Status:** Accepted
- **Date:** 2026-08-15
- **Deciders:** _TODO_

## Context

<!-- TODO: write in your own words. -->

## Alternatives considered

<!-- TODO: MBPP-only, adding CodeContests/APPS, synthetic functions. -->

| Option | Verdict |
| ------ | ------- |
|        |         |

## Decision

<!-- TODO -->

## Consequences

<!-- TODO -->

---

<!--
SOURCE MATERIAL (yours — rewrite, do not paste):
  - roadmap_week1.md §0, ADR-004 (the three-split table)
  - roadmap_week1.md Day 3 (contamination, val-is-not-test discipline)
  - PROJECT_PLAN.md Part V, risk #8 (contamination criticism)

THIS ADR MUST ANSWER (viva question bank, PROJECT_PLAN.md Part VII):
  Q11 — Your training data is in the base model's pretraining set.
        Doesn't that invalidate your results?

TWO POINTS THAT CARRY THE ADR:
  1. The val split is used for checkpoint selection, so it is NOT a clean
     test set. Say this out loud; it is a discipline point examiners probe.
  2. The third split (real PyPI functions) exists *because of* contamination.
     That is the whole reason it justifies two hours of manual curation.
-->
