# ADR-006: Mutation engine — custom AST implementation

- **Status:** Accepted; catalogue **reconciled with SRS Appendix A on 2026-10-26**; body is a **draft for the student's review**
- **Date:** 2026-09-21 (decision); body drafted 2026-10-26
- **Deciders:** Krishiv Sharma (student). Guide sign-off **outstanding**.
- **Drafted by:** the AI assistant, from `roadmap_week1.md` Day 5, the commit `a309c49` message, SRS M6/M7 and Appendix A, and the measurements of 26 October 2026.

## Context

Mutation scoring sits inside the reward loop, so it must be:

- **fast**, because it runs about 10,000 times per training run;
- **deterministic**, because a stochastic verifier makes an ablation uninterpretable (C3);
- **controllable**, with explicit operator families, stratified selection, equivalence handling and per-mutant records (FR-MU-01 to FR-MS-06).

## Alternatives considered

| Option | Verdict |
| ------ | ------- |
| `mutmut` | Rejected. Process-per-mutant, designed for whole projects, and not built for programmatic per-function, in-memory scoring. |
| `cosmic-ray` | Rejected for the same reason: per-mutant subprocess cost. |
| `MutPy` | Rejected. Unmaintained for current Python. |
| No mutation testing | Rejected. It is the project's thesis. |
| **Custom AST engine** | **Chosen.** |

The per-mutant subprocess cost is the deciding factor. Measured (`docs/anchoring_experiment.md`): about 180–240 ms per mutant with all mutants in one container, against about 2.3 s for one container per mutant.

## Decision

Python `ast.NodeTransformer` operators: exactly one change per mutant, no randomness anywhere, and stratified round-robin selection across families. Catalogue version 1 follows SRS Appendix A:

| Family | Change |
| ------ | ------ |
| ROR | Relational operator replacement |
| AOR | Arithmetic operator replacement, including `%` and augmented assignment |
| CRP | Constant replacement: numeric neighbour, non-empty string to `""` |
| BND | Boundary shift: integer comparison operands and slice bounds ±1 |
| CND | Condition negation: `if`/`while`, and `and` → `or` |
| SDL | Statement removal: never the terminal return |

Supporting rules:

- **Equivalence.** Three sound Appendix A criteria exclude provably equivalent mutants before selection, and the count is recorded.
- **Cache.** Mutant sets are cached by implementation digest, catalogue version and maximum count (FR-MU-07).
- **Isolation.** Each mutant runs in a forked child; its verdict comes from the exit status alone.

## Consequences

**Reconciliation.** Until 26 October 2026 the code used a different six-operator set: return-value replacement instead of SDL, no `and`→`or`, no `%`, and boundary shift on every integer. That set is kept as catalogue version 0, so the historical 0.93/0.00 anchoring figure reproduces exactly.

**Two defects found and fixed.**

- A non-terminating mutant was scored "killed", because pytest swallowed the alarm.
- The report could be forged from inside the suite.

The scoring semantics are now as documented: timeouts and import breakage are excluded from the denominator.

**Why the score never reaches 1.0 (viva Q13).** Equivalent mutants can never be killed. Only the cheap, provable ones are excluded; the rest is undecidable. Example: in `docs/anchoring_experiment.md` the surviving `n < -1` is *not* equivalent, and a missing test kills it.

**Operator overfitting (viva Q12).** Per-mutant outcomes are recorded with their family (FR-MS-06), so a policy that kills three families and ignores three can be detected in the training analysis. It cannot be detected in the aggregate score.
