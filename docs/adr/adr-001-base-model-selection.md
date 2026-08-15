# ADR-001: Base model — Qwen2.5-Coder-1.5B-Instruct

- **Status:** Accepted
- **Date:** 2026-08-15
- **Deciders:** _TODO_

## Context

<!-- TODO: write in your own words. -->

## Alternatives considered

<!-- TODO: DeepSeek-R1-Distill-Qwen-1.5B, SmolLM2-1.7B, anything >=3B. -->

| Option | Verdict |
| ------ | ------- |
|        |         |

## Decision

<!-- TODO -->

## Consequences

<!-- TODO -->

---

<!--
SOURCE MATERIAL (yours, from your own planning docs — do not paste, rewrite):
  - roadmap_week1.md §0, ADR-001 (comparison table + rationale)
  - PROJECT_PLAN.md §4.0 (one-line rationale)
  - PROJECT_PLAN.md §3.1 (hardware constraint that drives the size ceiling)

THIS ADR MUST ANSWER (viva question bank, PROJECT_PLAN.md Part VII):
  Q7  — Why Qwen2.5-Coder-1.5B specifically?
  Q11 — Your training data is in the base model's pretraining set.
        Doesn't that invalidate your results?   (shares ground with ADR-004)

THE POINT TO LAND: GRPO needs non-zero reward at initialisation. A policy
scoring ~0 everywhere produces no gradient signal. Everything else is secondary.
-->
