# ADR-009: Run the trained adapters live on the laptop, labelled as a different build

- **Status:** Accepted
- **Date:** 2026-11-05
- **Deciders:** Krishiv Sharma

## Context

The web app's live screen ([ADR-008](./adr-008-local-web-ui.md)) can only run the untrained model, so a viewer never sees a trained policy working. B2, B3 and B4 exist only as stored results, measured at fp16 on a Kaggle T4.

The adapters themselves are small: plain PEFT LoRA, rank 16, 17 MB each. `llama-server` can apply GGUF LoRA adapters to the quantised base model already on the laptop, and can select them per request. Nothing here may be presented as a research result: earlier runs show the build and serving path change behaviour a lot (B0 mutation score is 0.03 on the 4-bit build and 0.15 at fp16).

## Alternatives considered

| Option | Verdict |
| ------ | ------- |
| Keep untrained only | Honest, but leaves the main limitation of the demo in place. |
| Run the fp16 model through `transformers` on the CPU | Needs torch and about 6 GB of free RAM, on an 8 GB laptop. Far too slow to demonstrate. |
| Merge each adapter into a separate quantised GGUF | Needs the base weights and conversion tooling, and costs about 1 GB per policy. |
| Run llama.cpp's `convert_lora_to_gguf.py` | Works in principle, but means executing downloaded code and installing torch for a job that only rewrites a file format. |
| **A small converter of our own, with `--lora` on the existing server** | **Chosen.** No new dependencies, the output is 17 MB per adapter, and the server validates what it loads. |

## Decision

- `scripts/convert_adapters_to_gguf.py` rewrites PEFT LoRA safetensors as GGUF LoRA files, with no torch. The converted files stay outside the repository, next to the base model.
- `configs/serving/demo.yaml` lists the live policies. A policy is a prompt plus an ordered list of adapters. The trained ones use the prompt they were evaluated with.
- The server starts with every adapter loaded and none applied. Each request names the adapters it wants, so switching policy needs no restart.
- If a policy's adapter file is missing, the page does not offer that policy.
- Every live result from a trained policy is labelled as the 4-bit CPU conversion, not the evaluated fp16 build. Stored results remain the only evidence.

## Consequences

- **Positive:** the demo can show the base model and the trained policies on the same function, on the laptop, offline.
- **Negative:** a viewer could read a live result as a measurement, which the labels must prevent. A LoRA trained against fp16 weights is applied here to 4-bit weights, so its behaviour may differ from the evaluated policy.
- **Checked before acceptance:** the server loads the files. With adapters at scale 0 the output matches the base model exactly, and selecting adapters changes it. On a seeded sample of 6 held-out tasks (`docs/evidence/webapp/live_policy_check.json`), mean reward was B0 0.30, B1 0.68, and 0.85 for each of B2, B3+ and B4+.
- **Default policy:** B3+. On ten basic functions fixed before any result was seen (`docs/evidence/webapp/teacher_functions_check.json`), B3+ averaged 0.80 with 8 of 10 suites correct on the function and none cut off by the token limit; B1 averaged 0.72, 7 of 10, one cut off.
- **What that check does not show:** on those 6 tasks B2, B3+ and B4+ wrote identical text. At the demo's low temperature the RL adapters often change nothing, so a live run cannot show RL beating fine-tuning. Only the stored results can speak to that.
- **Server default:** `llama-server` applied loaded adapters to a request that named none, despite `--lora-init-without-apply`. So the launcher sets the default scales to 0, and the pipeline always sends an explicit scale for each adapter.
- **Revisit if:** a live policy behaves clearly worse than its stored result suggests. Then remove it from the page, rather than explain it away.
