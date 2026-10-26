# ADR-005: Baseline ladder — B0 to B5 (SRS labelling)

- **Status:** Accepted; **relabelled to SRS Appendix C on 2026-10-26**; body is a **draft for the student's review**
- **Date:** 2026-08-15 (decision); relabelled and drafted 2026-10-26
- **Deciders:** Krishiv Sharma (student). Guide sign-off **outstanding**.
- **Drafted by:** the AI assistant, from SRS Appendix C, `roadmap_week1.md` §0 and `PROJECT_PLAN.md` §3.5.

## Context

A result with no baseline means nothing (RQ2). The ladder also makes the project robust to failure: every rung is submittable on its own (SRS §2.6, §5.6).

The original roadmap labelled the classical generator (Pynguin) as **B4**. The SRS labels the coverage-anchored ablation as **B4** and the classical generator as **B5**. The SRS is the requirements baseline, so its labels are adopted everywhere: code, configs, documents and the presentation.

## Alternatives considered

| Option | Verdict |
| ------ | ------- |
| No baseline | Rejected. Nothing to compare against. |
| One prompted baseline | Rejected. Cannot separate the effect of demonstrations from the effect of training. |
| Comparing with published numbers | Rejected. Different metrics, harnesses and decoding, which violates FR-BL-04. |
| **SRS ladder B0–B5** | **Chosen.** |

## Decision

| Id | Configuration | Status on 27 Oct 2026 |
| -- | ------------- | --------------------- |
| B0 | Zero-shot prompting | Pilot run (seeded subset, local CPU) |
| B1 | Few-shot prompting, 3 MBPP exemplars | Pilot run (seeded subset, local CPU) |
| B2 | Supervised fine-tuning on quality-filtered data | Data builder implemented; not trained |
| B3 | GRPO with the mutation-anchored reward | Integration code and configs; not trained |
| B4 | GRPO with the coverage-anchored reward (`w5 = 0`) | Config `coverage_ablation.yaml`; not trained |
| B5 | Classical generator (Pynguin) | Conditional; first on the SRS cut list; not started |

All rungs are evaluated by the same harness (`eval/harness.py`, FR-BL-04), with identical decoding parameters (FR-BL-03) and inference tokens recorded (FR-BL-05).

## Consequences

**B0 and B1 should have existed by Day 7.** They exist only as pilots now: the CPU generates about 15 tokens/s, so a full-split evaluation takes many hours. Full-split runs need the same command with `tasks_per_split: null`, ideally on a free hosted GPU.

**If GRPO never converges,** B0–B2 plus the reward audit still make a comparative study with a reward-design analysis, which the SRS records as a submittable result.
