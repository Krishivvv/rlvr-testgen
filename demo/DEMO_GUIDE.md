# How to demonstrate RLVR-TestGen

Everything below runs on the laptop: no GPU and no internet. It was rehearsed end to end on 4 Nov 2026.

## Before you start (do this before the session)

1. **Start Docker Desktop** and wait until `docker info` works. The verifier cannot run without it, and it refuses rather than running model-written code unsandboxed.
2. Open a terminal in `rlvr-testgen`.
3. Do one dry run of the command below, so the model file is in the disk cache and the Docker image exists.

## Recommended: the web app

```powershell
powershell -ExecutionPolicy Bypass -File demo\run_app.ps1
```

It checks Docker, starts the model and its trained adapters, and opens <http://127.0.0.1:8000>. Check that both dots in the header are green, and that the Policy selector shows B0 to B4+. Rehearsed on 5 Nov 2026. A live run took about 30 seconds. Close other heavy programs first: this laptop has 8 GB of RAM.

### 1. Coverage vs mutation (about 20 s)

Open **Coverage vs mutation** and press **Run it live in the sandbox**. No language model is involved here.

| Suite | Branch coverage | Mutation score | Bugs caught |
| ----- | --------------- | -------------- | ----------- |
| Thorough | 100% | 0.92 | 12 of 13 |
| Hollow (no assertions) | 100% | 0.00 | 0 of 13 |

**What to say:** "Both suites score 100% coverage, but the second has no assertions and catches nothing. Coverage says a line ran, not that a test would notice if it were wrong. That is why my reward counts bugs caught."

### 2. Try it (about 30 s)

Open **Try it**. `grade` is already filled in, with **B3+**, your final trained model, selected. Press **Generate tests**. I chose this example because it shows the gap clearly.

In the rehearsal, this gave:

- **Reward:** 0.882
- **Tests on the correct function:** all passed
- **Branch coverage:** 83%
- **Planted bugs caught:** 15 of 19

**What to say:** "My trained model wrote tests for 90, 75 and 50, and they pass. But 4 planted bugs survive. Nothing checks 89, 74 or 49, so moving a boundary goes unnoticed, and nothing tests the F grade at all."

Say this plainly, because a professor may ask: "This is my trained adapter converted to run on this laptop's CPU. It is a demonstration. The results I report were measured on a GPU build, and they are on the third screen."

### Let the professor write their own function

This is the main event. Press **Clear**, and ask them to type any basic Python function. The Function name box fills itself in. Press **Generate tests**.

Point at **What actually ran**: it lists each generated test, whether it passed, and the real failure line. Everything runs in the Docker sandbox.

In a check on ten basic functions fixed in advance (factorial, is_prime, grade and so on), 8 of 10 suites were correct on the function, with a mean reward of 0.80. So expect the occasional wrong test. **If a test fails, read the line aloud:** `assert 5 == 3, where 5 = f(1, 2)` means the function returned 5 and the model expected 3. The model got the expected value wrong, and the verifier caught it. That is the system working. Press **Try another sample** for a different attempt.

**What a professor can and cannot type.** These were all run for real on 5 Nov 2026:

| They type | What happens |
| --------- | ------------ |
| Any ordinary top-level function | Works, and uses the imports and helpers it needs |
| A method inside a class | Stops at once, and says to move it out of the class |
| A function using numpy or another package | The page says the sandbox does not have that package. It has no network and cannot install anything |
| A function using `input()`, files or the network | The tests fail with that error, shown on the page, because the sandbox blocks them |
| A function that never returns | Stopped at the time limit, and the page says so |
| A function that only prints | Runs, but scores low: with no return value there is little to check |
| Code with a bug in it | The tests fail on it, the error is shown, and the planted bugs are skipped until it is fixed |

### 3. Show what training changed (about 2 minutes)

Paste this held-out HumanEval function. The Function name box fills itself in.

```python
def encode(message):
    """
    Write a function that takes a message, and encodes in such a
    way that it swaps case of all letters, replaces all vowels in
    the message with the letter that appears 2 places ahead of that
    vowel in the english alphabet.
    Assume only letters.

    Examples:
    >>> encode("test")
    'TGST'
    >>> encode("This is a message")
    'tHKS KS C MGSSCGG'
    """
    vowels = "aeiouAEIOU"
    vowels_replace = dict([(i, chr(ord(i) + 2)) for i in vowels])
    message = message.swapcase()
    return "".join([vowels_replace[i] if i in vowels else i for i in message])
```

Run **B0**, then **B2**. In the check, B0 ran out of tokens (reward 0.00) and B2 wrote a short suite that scored 1.00.

**What to say:** "The untrained model rambles until it runs out of room. The fine-tuned one writes a short, valid suite. I chose this function because it shows the difference well. Over a seeded sample of 6 held-out tasks, mean reward was 0.30 for B0, 0.68 for B1 and 0.85 for B2."

**Be ready for this question: "Does B3+ beat B2 live?"** Answer: "Not visibly. On those 6 tasks B2, B3+ and B4+ wrote identical tests, because the RL change is small at the demo's low temperature. And B2 and B3+ both write a wrong test for `shipping_band` live, scoring 0.30. The live screen also uses a 4-bit conversion, not the build I evaluated, so it is a demonstration. The evidence for RL is on the next screen."

**Paste your own function** if asked. Press **Try another sample** for a different output from the same policy. Results vary: a policy can write a wrong test, or run out of tokens on a repetitive list. The page says which happened.

### 4. Results (no waiting)

Open **Results**. These are stored results, not live runs, and this screen works with Docker off.

**What to say:** "Fine-tuning and RL both improved on the baselines. RL at the higher learning rate added +0.047 over fine-tuning, with a confidence interval that excludes zero. But the mutation reward was not distinguishable from the coverage reward, at -0.004 with an interval that spans zero. So my main hypothesis is not supported so far." Point out the **Read with care** box yourself: the higher rate was chosen after seeing the first result, and has two seeds, not the planned three.

Under **Research metrics**, click a **run** link to show the stored run behind a number.

### If the live run fails on the day

Press **Show recorded run**. It shows a real run saved from this same pipeline, clearly labelled as recorded. Results also works with nothing running.

| Symptom on the page | Fix |
| ------------------- | --- |
| Sandbox shows "down" | Start Docker Desktop and wait. The page updates by itself |
| Model server shows "down" | Close the window and run `demo\run_app.ps1` again |
| "The local server is not responding" | Run `demo\run_app.ps1` again |
| Port 8000 is already in use | Run it with `-Port 8001`, and open that address instead |

## The command-line version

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
assert shipping_band(20) == "standard"  # wrong: 20 kg is "freight"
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
