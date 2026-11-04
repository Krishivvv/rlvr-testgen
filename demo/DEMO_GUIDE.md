# How to demonstrate RLVR-TestGen

Everything below runs on the laptop: no GPU and no internet. It was rehearsed end to end on 4 Nov 2026.

## Before you start (do this before the session)

1. **Start Docker Desktop** and wait until `docker info` works. The verifier cannot run without it, and it refuses rather than running model-written code unsandboxed.
2. Open a terminal in `rlvr-testgen`.
3. Do one dry run of the command below, so the model file is in the disk cache and the Docker image exists.

## The one command

```powershell
powershell -ExecutionPolicy Bypass -File demo\run_demo.ps1
```

It takes about 2–3 minutes and has three steps. **Plug the laptop in and keep the lid open:** on battery it sleeps after 15 minutes. **Do not run anything else that uses Docker at the same time:** the tests and the demo clean up containers on start, which can kill one that is running.

### Step 1: why coverage is not enough (about 20 s)

The same function gets two test suites, and every planted bug is run against each.

| Suite | Branch coverage | Mutation score | Bugs caught |
| ----- | ---: | ---: | ---: |
| Thorough | 100% | 0.92 | 12 of 13 |
| Hollow (no assertions) | 100% | 0.00 | 0 of 13 |

**What to say:** "Coverage gives these two suites the same score. One checks everything, the other checks nothing. Mutation testing tells them apart, so that is what we reward."

### Step 2: the model starts

llama.cpp loads the untrained base model on the CPU. Nothing to say here.

### Step 3: generate, run, and report the evidence (about 1–2 minutes)

The model writes tests for `shipping_band` in `demo/shop.py`. They are then **executed in the Docker sandbox** and scored. In the rehearsal it wrote:

```python
assert shipping_band(20) == "standard"   # wrong: 20 kg is "freight"
```

The tool reported:

```
reward 0.400
  short-circuited at: reference_failed
  + branch_coverage    raw 1.000 x 0.20 = 0.200
  + passes_on_correct  raw 0.000 x 0.20 = 0.000
  + mutation_score     raw 0.000 x 0.40 = 0.000  [not evaluated]
branch coverage 1.00   mutation score 0.00
```

**What to say:** "The model's tests look right and reach 100% of the code. But they fail on the *correct* function, because the model got the boundary wrong, so the verifier refuses to give them any mutation credit. Coverage alone would rate this 100%. Getting expected values right is what training has to improve."

The sampling seed is fixed, and this output repeated exactly on a second run, but a different model build or machine could produce different tests. If the suite happens to pass, that's fine too: point out the mutation score it earned instead.

## Try it on your own code

```powershell
uv run python scripts/generate_tests.py path\to\module.py function_name
```

This needs a running `llama-server`; `demo\run_demo.ps1` shows the command. The examiner can name any top-level function.

## Show that the sandbox holds

```powershell
uv run pytest tests/test_sandbox.py -q
```

This runs the attack set (infinite loop, memory bomb, fork bomb, network access, file writes, and so on) against the real sandbox.

## Show the evidence behind any number

- `docs/results.md` and `docs/results_training.md`: every row names the run that produced it.
- `docs/evidence/runs/<run_id>/manifest.json`: the config digests, model hash, sandbox report and commit for that run.

## If something goes wrong

| Symptom | Fix |
| ------- | --- |
| "Docker daemon not reachable" | Start Docker Desktop and wait for it to finish starting |
| Step 3 is very slow | Close other programs; the CPU model needs about 2 GB of RAM and all 4 cores |
| Port 8089 is already in use | A previous server is still running: `Stop-Process -Name llama-server` |
