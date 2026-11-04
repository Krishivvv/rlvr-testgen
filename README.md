# RLVR-TestGen

**Mutation-Anchored Reward Design for Automated Unit Test Generation using Reinforcement Learning with Verifiable Rewards**

B.Tech CSE major project. Krishiv Sharma (2023BTCSE007, JLU08441), Jagran Lakecity University, Bhopal. Guide: Dr. Dileep Kumar Singh.

> **Status, 4 November 2026.** Full-split B0 and B1 baselines, B2 supervised fine-tuning, and controlled B3 vs B4 GRPO runs have all been run on free compute and rechecked from their raw records. See [`docs/results_training.md`](docs/results_training.md), [`docs/results.md`](docs/results.md), [`docs/RUN_LEDGER.md`](docs/RUN_LEDGER.md) and [`docs/limitations.md`](docs/limitations.md). To demonstrate it: [`demo/DEMO_GUIDE.md`](demo/DEMO_GUIDE.md).

## The problem and the idea

A language model asked for unit tests writes code that *looks* like a test suite. Whether it would catch a bug is another matter. Code coverage cannot tell the difference: a test that calls a function and asserts nothing gets 100% coverage.

Measured here ([`docs/anchoring_experiment.md`](docs/anchoring_experiment.md)):

| Suite | Statement coverage | Branch coverage | Mutation score |
| ----- | -----------------: | --------------: | -------------: |
| Checks every path | 100% | 100% | **0.92** |
| Calls every path, asserts nothing | 100% | 100% | **0.00** |

**Mutation testing** plants small bugs (mutants) and counts how many the tests catch. This project uses that **mutation score as the reward** for reinforcement learning (RLVR with GRPO), so a model is rewarded for tests that detect defects, not tests that look plausible.

## Research questions

1. Does a mutation-anchored reward beat a coverage-only reward at matched compute? *Tested with B3 vs B4; see [`results_training.md`](docs/results_training.md). **No detectable advantage for the mutation reward**, at either learning rate. Few seeds; the higher rate was a post-hoc change.*
2. Does RL beat zero-shot, few-shot and supervised fine-tuning at a matched inference budget? *Fine-tuning (B2) beat prompting. RL improved on B2 on HumanEval at the higher learning rate, and barely moved at the planned one.*
3. How, and how often, is a verifiable reward exploited? *Adversarial audit of 15 attacks, with residuals found.*
4. Do improvements transfer to real code outside the benchmarks? *A 47-function out-of-distribution split is built; review pending.*

## Architecture

```mermaid
flowchart LR
    D[(Corpus v1<br/>MBPP 962 · HumanEval 164 · real 47)] --> P[Prompt template]
    P --> G[Generator<br/>llama.cpp CPU / transformers GPU]
    G -->|completion| X[Extraction + structural analysis<br/>7 AST detectors]
    X -->|valid suite| S[Docker sandbox, one container<br/>reference run under coverage<br/>+ each mutant in a forked child]
    M[Mutation engine<br/>SRS Appendix A, cached] --> S
    S --> R[Composite reward<br/>per-term breakdown + config digest]
    X --> R
    R --> E[Evaluation harness<br/>append-only records, pass@k]
    R --> T[GRPO trainer<br/>checkpoints + health monitor]
```

Details: [`docs/architecture.md`](docs/architecture.md). Design decisions: [`docs/adr/`](docs/adr/) (ADR-001 to ADR-007; drafts pending the student's review).

## Installation

Requires [`uv`](https://docs.astral.sh/uv/) and Docker. On Windows: Docker Desktop on WSL2, with WSL memory capped in `%USERPROFILE%\.wslconfig`.

```bash
uv sync                                  # Python 3.11 is fetched from .python-version
uv run pre-commit install
docker build -f docker/sandbox.Dockerfile -t rlvr-testgen-sandbox:latest docker/
```

## Checks

```bash
make lint            # ruff check, ruff format --check, mypy --strict on src/
make test            # full suite; Docker-backed tests skip if no daemon...
RLVR_REQUIRE_DOCKER=1 uv run pytest    # ...or fail, which is what CI does
```

## Usage

| Task | Command |
| ---- | ------- |
| Build and verify the corpus | `uv run python scripts/build_datasets.py` |
| Re-harvest the real split | `uv run python scripts/harvest_real_functions.py` |
| Coverage vs mutation demo | `uv run python scripts/demo_coverage_gap.py` |
| Adversarial reward audit | `uv run python scripts/run_reward_audit.py` |
| Reward latency profile | `uv run python scripts/profile_reward.py --tasks 200` |
| Evaluate a baseline (needs `llama-server`) | `uv run python scripts/run_eval.py configs/eval/b0_pilot.yaml [--smoke]` |
| Regenerate the results tables | `uv run python scripts/make_results.py experiments/runs/<run>...` |
| Tests for your own function | `uv run python scripts/generate_tests.py file.py function` |
| Quality-filtered SFT data | `uv run python scripts/build_sft_dataset.py --smoke` |

The reward on its own:

```python
from rlvr_testgen.rewards.composite import CompositeReward

with CompositeReward() as reward:  # configs/reward/default.yaml
    result = reward.score(model_output, function_code=src, function_name="f")
print(result.summary())  # every term, raw and weighted, plus the config digest
```

Local model setup and the (future) training procedure: [`docs/training_runbook.md`](docs/training_runbook.md).

## Results so far

| What | Result | Record |
| ---- | ------ | ------ |
| Sandbox: eight FR-SX-10 attack classes | all contained | `tests/test_sandbox.py` |
| Coverage vs mutation (anchoring experiment) | 100%/100% for both suites; mutation 0.92 vs 0.00 | [`anchoring_experiment.md`](docs/anchoring_experiment.md) |
| Reward: perfect / hollow / wrong target / invalid | 0.969 / 0.300 / 0.100 / 0.000 | `tests/test_reward.py` |
| Adversarial audit | 15 attacks; 3 found by the audit; residuals 12 (1.00), 6 and 15 (0.70), 11 (0.69) | [`reward_audit.md`](docs/reward_audit.md) |
| Reward latency (200 tasks, full path) | median 3.87 s, p95 15.7 s; misses the SRS 2 s target | [`reward_performance.md`](docs/reward_performance.md) |
| B0 / B1, full splits | 11,715 scored suites, 0 measurement failures | [`results.md`](docs/results.md) |
| B0 to B4 on held-out tasks | one model build; per-seed; paired intervals | [`results_training.md`](docs/results_training.md) |
| Recheck of every run | all pass; failed attempts recorded | [`RUN_LEDGER.md`](docs/RUN_LEDGER.md) |

## Repository map

```
src/rlvr_testgen/
  sandbox/      Docker executor, structured results
  data/         schema (with provenance), loaders, reference verification
  metrics/      extraction, structure, execution, coverage, mutation, operators,
                combined (one-container path), isolation (forked runs)
  rewards/      config, components, composite reward, adversarial catalogue
  models/       generator backends
  eval/         prompts, harness, runner
  training/     checkpointing, monitor, GRPO and SFT trainers
  analysis/     reward-hacking categorisation
configs/        reward/, prompts/, eval/, training/, audit/
docs/           ADRs, results, audit, latency, limitations, SRS reconciliation, report
```

## Reports and records

- Stage I report: [`docs/STAGE_I_REPORT.md`](docs/STAGE_I_REPORT.md)
- SRS deviations and decisions: [`docs/srs_reconciliation.md`](docs/srs_reconciliation.md)
- Limitations: [`docs/limitations.md`](docs/limitations.md) · technical debt: [`docs/tech_debt.md`](docs/tech_debt.md)
- Datasets and provenance: [`docs/datasets.md`](docs/datasets.md), [`docs/corpus_manifest.json`](docs/corpus_manifest.json)

## References

- Y. Jia and M. Harman, "An Analysis and Survey of the Development of Mutation Testing," *IEEE Transactions on Software Engineering* 37(5), 2011.
- L. Inozemtseva and R. Holmes, "Coverage Is Not Strongly Correlated with Test Suite Effectiveness," *ICSE* 2014.
- R. Just et al., "Are Mutants a Valid Substitute for Real Faults in Software Testing?," *FSE* 2014.
- J. Austin et al., "Program Synthesis with Large Language Models," arXiv:2108.07732, 2021 (MBPP).
- M. Chen et al., "Evaluating Large Language Models Trained on Code," arXiv:2107.03374, 2021 (HumanEval, pass@k).
- Z. Shao et al., "DeepSeekMath," arXiv:2402.03300, 2024 (GRPO).
- DeepSeek-AI, "DeepSeek-R1," arXiv:2501.12948, 2025.
- E. J. Hu et al., "LoRA," *ICLR* 2022.
- B. Hui et al., "Qwen2.5-Coder Technical Report," arXiv:2409.12186, 2024.
- D. Amodei et al., "Concrete Problems in AI Safety," arXiv:1606.06565, 2016.
- S. Lukasczyk and G. Fraser, "Pynguin: Automated Unit Test Generation for Python," *ICSE Demonstrations* 2022.

## Licence

Not yet chosen. Choose one before making the repository public. Third-party code in `data/real_functions.jsonl` keeps its own licence, recorded per record: PSF-2.0 for CPython, Apache-2.0 for `requests`.
