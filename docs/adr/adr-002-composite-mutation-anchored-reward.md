# ADR-002: Reward function — composite and mutation-anchored

- **Status:** Accepted; weights **provisional**; body is a **draft for the student's review**
- **Date:** 2026-08-15 (decision); body drafted and revised after the audit, 2026-10-26
- **Deciders:** Krishiv Sharma (student). Guide sign-off **outstanding**.
- **Drafted by:** the AI assistant, from SRS §3.2.8 and Appendix B, `PROJECT_PLAN.md` §1.2–1.3 and §4.0, and the measured audit in `docs/reward_audit.md`.

## Context

The policy is optimised against whatever the reward rewards (Goodhart's law; SRS §3.2.9).

- A reward of "the tests pass" is maximised by `assert True`.
- A reward of coverage is maximised by calling every path and asserting nothing. This is demonstrated in `docs/anchoring_experiment.md`: 100% branch coverage, 0.00 mutation score.

Constraint C1 rules out a learned judge or a language model in the reward. Every term must come from running the code or from static analysis.

## Alternatives considered

| Option | Verdict |
| ------ | ------- |
| Language model as judge | Rejected. Not verifiable, which violates C1. The policy can learn to please the judge. Each rollout also costs API calls. |
| Pass/fail only | Rejected. `assert True` gets full marks. |
| Coverage only | Rejected as the objective, because it cannot separate checking from executing. Kept as the B4 ablation arm (`configs/reward/coverage_ablation.yaml`) to test RQ1. |
| Mutation score only | Rejected as the only term. Early in training most completions score zero, so the signal is too sparse; the low-weight validity and execution terms supply gradient there (SRS Appendix B). |
| **Composite, mutation-anchored** | **Chosen.** |

## Decision

```
R = 0.10·validity + 0.10·execution + 0.20·passes_on_correct
  + 0.20·branch_coverage + 0.40·mutation_score
  − 0.30·triviality − 0.10·length,                 clamped to [0, 1]
```

- **Configuration only.** All values live in `configs/reward/default.yaml`, and nothing has a source-code default (FR-RW-06). Every reward records the SHA-256 digest of its configuration.
- **Triviality penalty.** Derived from the structural inventory (FR-RI-03): 1.0 for a suite-level defect, otherwise the fraction of defective tests.
- **Length penalty.** Zero up to 600 lexical tokens, then rising continuously.

**The weights are provisional (viva Q6).** They are the SRS Appendix B starting point. They have not been tuned, and nothing in this project derives them. The ablation varies exactly one of them: `w5 = 0`, not redistributed.

## Consequences

**Measured on 26 October 2026** (`docs/reward_audit.md`, `docs/reward_performance.md`):

- A thorough suite scores 0.969 and a hollow suite 0.300.
- Twelve SRS attacks plus three found during the audit were scored. Five SRS attacks are mitigated outright. One (assertion shotgunning) remains fully effective at 1.000. Two more (reference copy, introspection) keep 0.700, because their mutation kills are real.
- No mitigation lowered a legitimate suite below the 0.80 floor.

**Open decision.** Zeroing the mutation term when `reference_copy` or `target_introspection` fires would close attacks 6 and 15. It is a reward-design change, so it is left for the student and guide rather than applied silently.

**Biggest weakness (viva Q15).** Six syntactic defect families measure robustness against those families, not against real defects. Validation against a corpus of real historical bugs (Defects4J-style) is the natural next step.
