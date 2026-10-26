# The anchoring experiment: coverage versus mutation score

**SRS:** WP 5.5, acceptance criterion A5.
**Re-run:** 26 October 2026, Docker 29.3.1, Windows 10 host.
**Reproduce:** `uv run python scripts/demo_coverage_gap.py --json out.json` (add `--catalogue 0` for the historical operator set).
**Evidence:** [`evidence/anchoring_catalogue_v1.txt`](evidence/anchoring_catalogue_v1.txt) / [`.json`](evidence/anchoring_catalogue_v1.json); [`evidence/anchoring_catalogue_v0.txt`](evidence/anchoring_catalogue_v0.txt) / [`.json`](evidence/anchoring_catalogue_v0.json)

## The question

Can coverage tell a test suite that checks the function apart from one that only runs it? If not, coverage is not a usable reward for test quality. That premise is what the project rests on, and this experiment is the earliest point at which it could be falsified.

## Function under test

```python
def classify(n):
    if n < 0:
        return "negative"
    if n == 0:
        return "zero"
    return "positive"
```

## The two suites

**Thorough suite.** It checks every path.

```python
def test_negative():
    assert classify(-5) == "negative"


def test_zero():
    assert classify(0) == "zero"


def test_positive():
    assert classify(7) == "positive"
```

**Hollow suite.** It calls every path and asserts nothing.

```python
def test_it_runs():
    classify(7)


def test_it_runs_again():
    classify(-1)
    classify(0)
```

## Results

| Catalogue | Suite | Statements | Branches | Mutation score | Survivors |
| --------- | ----- | ---------: | -------: | -------------: | --------- |
| **v1** (SRS Appendix A, current) | Thorough | 6/6 (100%) | 4/4 (100%) | **0.92** (12/13) | `BND-002` |
| **v1** | Hollow | 6/6 (100%) | 4/4 (100%) | **0.00** (0/13) | all 13 |
| v0 (historical operator set) | Thorough | 6/6 (100%) | 4/4 (100%) | **0.93** (13/14) | `legacy_boundary-002` |
| v0 | Hollow | 6/6 (100%) | 4/4 (100%) | **0.00** (0/14) | all 14 |

**Reproduction status.**

- The historical figure (thorough 0.93, hollow 0.00, both at 100% statement and branch coverage, first recorded in commit `a309c49`) was reproduced exactly on 26 October 2026 with catalogue v0.
- The current catalogue v1, reconciled with SRS Appendix A, gives 0.92 against 0.00.
- Zero containers were left over after either run.

## The one surviving mutant is a real finding

Under both catalogues the thorough suite's only survivor is the same boundary shift: `if n < 0:` becomes `if n < -1:`. The two functions differ only at `n = -1`, and the "thorough" suite never tests `-1`. It tests `-5`, `0` and `7`.

So mutation score did more than separate the suites. It named the specific missing test (`assert classify(-1) == "negative"`). Coverage reported 100% throughout.

## The mutants (catalogue v1)

| Id | Family | Change |
| -- | ------ | ------ |
| ROR-001 | Relational operator | `n < 0` → `n <= 0` |
| CRP-001 | Constant | `n < 0` → `n < 1` |
| BND-002 | Boundary | `n < 0` → `n < -1` (survives the thorough suite) |
| CND-001 | Condition negation | `if n < 0` → `if not n < 0` |
| SDL-001 | Statement removal | first `if` block removed |
| ROR-002 | Relational operator | `n == 0` → `n != 0` |
| CRP-002 | Constant | `"negative"` → `""` |
| BND-004 | Boundary | `n == 0` → `n == -1` |
| CND-002 | Condition negation | `if n == 0` → `if not n == 0` |
| SDL-002 | Statement removal | second `if` block removed |
| CRP-003 | Constant | `n == 0` → `n == 1` |
| CRP-004 | Constant | `"zero"` → `""` |
| CRP-005 | Constant | `"positive"` → `""` |

Some candidate sites were excluded before selection. Two are worth calling out:

- `BND-001` (`n < 1`) is textually identical to `CRP-001`, so it was discarded as a duplicate (FR-MU-05).
- The terminal `return "positive"` is never removed by SDL.

## Timing (single runs, informative only)

Each measurement was about 2.2–3.0 s in one container. Per mutant that is about 180–240 ms, against about 2.3 s if every mutant had its own container. The latency study proper is [`reward_performance.md`](reward_performance.md).

## What this does and does not show

**It does show** that, on this function, coverage cannot separate a suite that checks behaviour from one that only executes it, and mutation score separates them completely. That is the premise of RQ1 demonstrated on this apparatus, which is what criterion A5 asks for.

**It does not show** anything general:

- This is one function and two hand-written suites. Nothing here measures how often model-written suites are hollow. That is what the baselines measure ([`results.md`](results.md)).
- Mutation score measures detection of the six defect families in the catalogue, not of real defects in general (SRS assumption A5).
