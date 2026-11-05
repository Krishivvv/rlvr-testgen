# Front end: what a demo UI would need

**Now built.** Launch it with `demo\run_app.ps1`; see the README's "Web app" section and [ADR-008](adr/adr-008-local-web-ui.md). This page is kept as the requirements it was built from.

## Is a front end needed?

**No, not to demonstrate the project.** `demo\run_demo.ps1` already shows everything in about 3 minutes. The SRS also allows a command-line form of the serving component (FR-SR-07).

**It would still help in one way:** a professor can see a reward breakdown and result charts at a glance, and can paste their own function without watching a terminal.

**Recommendation:** if you build one, keep it small and local: a one-page tool with the three screens below. Don't let it become a second project before your presentation.

## The core constraints

| Constraint | What it means for the UI |
| ---------- | ------------------------- |
| Runs on the laptop, with no GPU or internet | Local only, on `localhost`; no hosting or accounts |
| Generating and scoring takes about 1–2 minutes per function | Must show progress and steps; never look frozen |
| One generation at a time (`llama-server --parallel 1`) | Disable the button while a run is in progress |
| Docker Desktop and `llama-server` must be running | Show their status at the top, and say clearly if one is down |
| Model-written code must only run in the sandbox | The UI must call the existing reward code; it must **never** execute generated code itself |
| User-pasted code is parsed, then run only in the sandbox | Same rule; `scripts/generate_tests.py` already extracts the function through the syntax tree |
| Starting tests during scoring can kill live containers | Don't offer "run tests" in the UI while scoring is running |
| The model shown live is the untrained 4-bit build | The screen must label it honestly; it is not the trained B2/B3 policy |

## Suggested screens

**1. Try it (the main screen)**
- *Input:* a code box, pre-filled with `shipping_band` from `demo/shop.py`, plus a function name.
- *Steps shown live:* extract function → model writes tests → run in sandbox → plant bugs → score.
- *Output:* the generated test code, the total reward, a bar per reward term, branch coverage, mutation score, and each planted bug as killed or survived.

**2. Coverage vs mutation**
- Thorough vs hollow suite side by side: both 100% coverage, mutation 0.92 vs 0.00.
- The most persuasive single view. It needs no model, and runs in about 20 seconds.

**3. Results**
- B0 to B4 chart on held-out tasks, and the B3 vs B4 comparison, read from the stored evidence files.
- Each number links to its run ID. Read-only, and it works with Docker off.

## What already exists for the UI to use

| Need | Existing code or file |
| ---- | ---------------------- |
| Extract a function from source | `function_source()` in `scripts/generate_tests.py` |
| Generate tests | `LlamaCppServerGenerator` in `src/rlvr_testgen/models/generator.py` |
| Score a suite, sandboxed | `CompositeReward.score(text, function_code=..., function_name=...)` in `src/rlvr_testgen/rewards/composite.py` |
| Full score breakdown as JSON | `RewardResult.to_dict()`: `reward`, `components`, `penalties`, `execution`, `coverage`, `mutation` (with per-mutant `outcomes`), `timings_s`, `sandbox_backend` |
| Check Docker | `backend_available()` in `src/rlvr_testgen/sandbox/factory.py` |
| Check the model server | `GET http://127.0.0.1:8089/health` |
| Coverage-gap numbers | `docs/evidence/anchoring_catalogue_v1.json` |
| B0 to B4 results | `docs/evidence/training_comparison.json` |
| Full-split baselines | `docs/evidence/runs/<run_id>/summary.json` |
| Every run and its recheck | `docs/evidence/run_audit.json`, `docs/RUN_LEDGER.md` |

## Decisions to put in your prompt

1. **Which screens?** All three, or only "Try it"? (My suggestion: all three, kept simple.)
2. **Which stack?** The simplest is **Streamlit** (pure Python, one file, about half a day of work, plain look). **FastAPI + a small web page** looks more polished and takes longer. My suggestion: Streamlit, unless looks matter a lot to your professor.
3. **Live or replayed?** Should "Try it" run the model live (1–2 minutes), or also offer stored examples that show instantly? I'd offer both, so a slow laptop can't ruin the demo, as long as stored ones are labelled as stored.
4. **Which model?** Only the untrained CPU model is practical live. To show the trained model, you would use stored outputs from the GPU runs, labelled as such.
5. **Branding?** Your university logo and the deck's teal and amber colours?
6. **Must-haves vs nice-to-haves?** For example: a dark theme, or exporting results.

## What must stay true whatever you choose

- All model-written code runs in the sandbox, never in the UI's own process.
- Every number shown comes from a run or an evidence file, and none is typed in.
- It says clearly which model and sandbox produced what's on screen.
