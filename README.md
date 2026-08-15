# RLVR Test Generator

**Mutation-Anchored Reward Design for Automated Unit Test Generation using
Reinforcement Learning with Verifiable Rewards**

> **Status:** Day 1 of 30 — scaffold only. No ML code, no results yet.
> Sections below are placeholders and are filled in on the days noted.

---

## Overview

<!-- TODO (Day 7): the problem, the core idea, and the research question.
     Raw material: PROJECT_PLAN.md §1.1–1.5. Rewrite for a reader who has
     never heard of mutation testing or RLVR. -->

_TBD_

---

## Architecture

<!-- TODO (Day 7): C4 context + container diagrams as Mermaid, per
     roadmap_week1.md Day 7. Diagrams must describe what the code does,
     not what Day 1 planned. -->

_TBD_

Design decisions are recorded as ADRs in [`docs/adr/`](docs/adr/):

| ADR | Decision |
| --- | -------- |
| [001](docs/adr/adr-001-base-model-selection.md) | Base model — Qwen2.5-Coder-1.5B-Instruct |
| [002](docs/adr/adr-002-composite-mutation-anchored-reward.md) | Reward function — composite and mutation-anchored |
| [003](docs/adr/adr-003-docker-execution-sandbox.md) | Execution sandbox — Docker, network-disabled, resource-capped |
| [004](docs/adr/adr-004-dataset-selection-and-splits.md) | Datasets — MBPP / HumanEval / hand-curated real functions |
| [005](docs/adr/adr-005-baseline-ladder.md) | Baseline ladder — B0 through B4 |

---

## Installation

Requires [`uv`](https://docs.astral.sh/uv/). Python 3.11 is fetched automatically
from [`.python-version`](.python-version) — no system Python 3.11 needed.

```bash
git clone <repo-url>
cd rlvr-testgen
make install          # uv sync + install pre-commit hooks
```

Verify:

```bash
make lint             # ruff check, ruff format --check, mypy strict on src/
make test             # pytest
```

Other targets: `make format` (applies fixes), `make clean` (removes caches and
build artefacts).

> ML dependencies are deliberately absent. They arrive in Week 2 as a separate
> `train` dependency group so a base install stays small and CPU-only.

### Docker (required for the execution sandbox)

Generated test code runs in a locked-down container, never on the host. You need
a reachable Docker daemon:

```bash
docker run --rm hello-world     # must succeed before the sandbox works
```

On Windows this means WSL2 + Docker Desktop. Cap the WSL2 VM first, in
`%USERPROFILE%\.wslconfig` — without it WSL2 takes roughly half of host RAM:

```ini
[wsl2]
memory=3GB
swap=2GB
autoMemoryReclaim=gradual
```

Build the sandbox image once:

```bash
docker build -f docker/sandbox.Dockerfile -t rlvr-testgen-sandbox:latest docker/
```

`SandboxExecutor.ensure_image()` also builds it on demand. Tests that need the
daemon carry the `docker` marker and skip cleanly without it:

```bash
uv run pytest -m "not docker"    # pure logic only, no daemon needed
```

<!-- TODO (Day 7): verify these steps from a clean clone in a fresh directory. -->

---

## Usage

<!-- TODO (Day 6+): CLI entry points from scripts/ — dataset build, evaluation,
     training, and the generate-tests-for-a-file demo. -->

_TBD_

---

## Experiments

<!-- TODO (Day 6+): how to reproduce each run. Config path, command, expected
     runtime, and where outputs land under experiments/. -->

_TBD_

---

## Results

<!-- TODO (Day 6 first numbers, frozen Day 21): 4 approaches x 5 metrics
     x 3 splits, with variance across 3 seeds. Do not populate this table with
     anything you have not actually measured. -->

_TBD_

---

## References

<!-- TODO: complete citations in the report's required format. Listed here by
     the names used in the project plan; fill in authors, venues, and years. -->

- Nygard — _Documenting Architecture Decisions_
- Jia & Harman — _An Analysis and Survey of the Development of Mutation Testing_
- Austin et al. — _Program Synthesis with Large Language Models_ (MBPP)
- Chen et al. — _Evaluating Large Language Models Trained on Code_ (HumanEval)
- DeepSeekMath — GRPO
- Hu et al. — _LoRA: Low-Rank Adaptation of Large Language Models_
- Amodei et al. — _Concrete Problems in AI Safety_
- Krakovna — _Specification Gaming_

---

## License

<!-- TODO: not yet chosen. Required before flipping the repo public in Week 4. -->

_TBD_
