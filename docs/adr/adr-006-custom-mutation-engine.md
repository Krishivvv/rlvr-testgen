# ADR-006: Mutation engine — custom AST implementation

- **Status:** Accepted
- **Date:** 2026-09-21
- **Deciders:** _TODO_

## Context

<!-- TODO: write in your own words. -->

## Alternatives considered

<!-- TODO: mutmut, cosmic-ray, MutPy, no mutation testing at all. -->

| Option | Verdict |
| ------ | ------- |
|        |         |

## Decision

<!-- TODO -->

## Consequences

<!-- TODO -->

---

<!--
SOURCE MATERIAL (yours - rewrite, do not paste):
  - roadmap_week1.md Day 5 (operator taxonomy, why not mutmut/cosmic-ray)
  - PROJECT_PLAN.md §4.0, ADR-006 row
  - Jia & Harman survey (operator taxonomy, equivalent mutant problem)

THIS ADR MUST ANSWER (viva question bank, PROJECT_PLAN.md Part VII):
  Q9  - Why write your own mutation engine instead of using mutmut?
  Q12 - How do you know the model is not overfitting to your six operators?
  Q13 - Your mutation score never reaches 1.0. Why?

MEASURED FACTS TO CITE (from the implementation, 2026-09-21):
  - 165 ms per mutant, all mutants sharing one container. One container per
    mutant would have been ~2.3 s each - a 14x difference, and the reason
    mutmut and cosmic-ray were rejected: both pay subprocess cost per mutant.
  - Generation is deterministic with no random seed: fixed node visit order,
    fixed operator order, round-robin selection across operators.
  - On the demo function, coverage rates a hollow suite at 100% statement AND
    100% branch. Mutation score rates it 0.00 against 0.93 for a thorough
    suite. That is the empirical case for the whole project.

THREE DESIGN DECISIONS THAT NEED DEFENDING:
  1. Mutants that break the module on import, or that never terminate, are
     excluded from the denominator rather than counted as kills. Every suite
     "detects" those - including one that checks nothing - so counting them
     would inflate exactly the scores this project exists to deflate.
  2. Mutant selection is a round-robin across operators, not a truncation of a
     flat list. Truncating would over-represent whichever operator runs first
     and turn the score into a measure of one bug class.
  3. A suite that fails on the unmutated function is refused a score outright,
     rather than being credited with killing everything.

THE LIMITATION TO STATE HONESTLY:
Six syntactic operators measure robustness against six classes of bug, not
against real-world defects in general. Validating against a real bug corpus
such as Defects4J is the natural next step. This is the answer to viva Q15.
-->
