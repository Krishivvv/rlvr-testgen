# ADR-008: A local FastAPI and React demo UI over the existing pipeline

- **Status:** Accepted
- **Date:** 2026-11-05
- **Deciders:** Krishiv Sharma

## Context

The project could only be demonstrated from a terminal. A demonstration needs three things a terminal shows poorly: a reward broken into its terms, per-mutant outcomes, and the stored results with their run IDs.

The constraints are the project's own. The demo runs on an 8 GB laptop with no GPU, offline after installation, and at no cost. All model-written code must execute in the sandbox. The reward run reports only when it finishes, and `llama-server` has a single slot. Nothing may change the research: not the reward, the evidence, or the methodology.

## Alternatives considered

| Option | Verdict |
| ------ | ------- |
| Stay command-line only | Meets the SRS (FR-SR-07), but a viewer cannot explore the results or see each mutant at a glance. |
| Streamlit or Gradio | Fast to build, but its look and rerun model fit poorly with live step progress and the mutant matrix. |
| Server-rendered HTML | No build step, but the charts and the progress view would need hand-written scripts anyway. |
| **FastAPI serving a built React and TypeScript page** | **Chosen.** The API is small and testable, and after one build the page is static files served from localhost. |
| Separate model-serving code path for the UI | Rejected. A second path could drift from the command line, or from the sandbox rule. |

## Decision

`rlvr_testgen.serving` holds a thin API over one shared pipeline, which `scripts/generate_tests.py` now uses too. `frontend/` holds the page, and `demo/run_app.ps1` starts everything.

- **Execution:** pasted code is only parsed with `ast`. Everything else happens in the existing sandbox through `CompositeReward`. Neither the API nor the page has any other way to run code.
- **One job at a time:** a second start is refused with HTTP 409, never queued. There is no cancel endpoint, so a scoring run cannot be interrupted from the UI.
- **Honest progress:** the pipeline reports real stages through an optional `on_stage` callback on `CompositeReward.score`, which does not affect the score. The tests and mutants run inside one sandbox run, so those two steps are shown running together, with an indeterminate indicator and no percentages.
- **Stored results are read-only:** the page reads `docs/evidence` and `docs/RUN_LEDGER.md`, and shows "unavailable" for anything missing. It never substitutes a zero.
- **Local only:** the server binds to 127.0.0.1 and rejects other `Host` headers. POST bodies must be JSON, so cross-site forms fail. Run IDs are checked against a pattern and a path check.
- **Prompt choice:** the page offers B0's and B1's prompts, set in `configs/serving/demo.yaml`, with B1's selected first. The command line keeps B0's. The model is the same untrained 4-bit build in both cases, and the page says so. B1's prompt is the default because, with B0's, the untrained model rarely writes a suite that passes on the correct function, so mutants would rarely be run.

## Consequences

- **Positive:** a viewer can see the full reward and every mutant, and can trace each stored result to its run. The command-line demo keeps working from the same code.
- **Negative:** Node is needed to build the page once, and `frontend/` adds a JavaScript dependency tree to maintain.
- **Limit:** at first the live model was untrained only. [ADR-009](./adr-009-trained-adapters-on-cpu.md) later added trained adapters.
- **Order:** this ADR was written alongside the implementation, not before it as the project rules ask.
