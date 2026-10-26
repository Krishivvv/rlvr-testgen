# ADR-001: Base model — Qwen2.5-Coder-1.5B-Instruct

- **Status:** Accepted (decision); text is a **draft for the student's review**
- **Date:** 2026-08-15 (decision); body drafted 2026-10-26
- **Deciders:** Krishiv Sharma (student). Guide sign-off **outstanding**.
- **Drafted by:** the AI assistant during the autonomous completion run, from `roadmap_week1.md` §0, `PROJECT_PLAN.md` §3.1 and §4.0, and the SRS. The plan asks for ADRs in the student's own words, so this text should be reviewed and rewritten before the viva.

## Context

GRPO learns from the *spread* of rewards within a group of completions for the same prompt (SRS assumption A3, FR-GR-02). If every completion scores zero, every advantage is zero and nothing is learned. The base model therefore has to write a passing, partly useful test suite at least some of the time *before* any training.

Two hardware constraints bound the choice:

- **Training (SRS C5):** a free-tier 16 GB GPU, with LoRA adapters, GRPO groups of about 4 completions, and roughly 2 GB of headroom (NFR-PF-04).
- **Development and baselines:** an 8 GB laptop with no GPU.

## Alternatives considered

| Option | Verdict |
| ------ | ------- |
| **Qwen2.5-Coder-1.5B-Instruct** | **Chosen.** Code-pretrained and instruction-tuned, so non-zero reward at initialisation is plausible. Fits free-tier GRPO with LoRA. A 4-bit GGUF build (about 1.1 GB) runs on the laptop CPU at about 15 tokens/s (measured 26 Oct 2026). |
| DeepSeek-R1-Distill-Qwen-1.5B | Reasoning-distilled. Long chains of thought inflate rollout length, which makes GRPO slower and uses more memory. |
| SmolLM2-1.7B | Faster, but weak on code. Risks an all-zero reward signal at initialisation. |
| Any model of 3B parameters or more | Does not fit free-tier GPU memory with rollouts; cannot be used for CPU baselines at a usable speed. |

## Decision

Use `Qwen/Qwen2.5-Coder-1.5B-Instruct`:

- **On the laptop** for the prompting baselines, through llama.cpp with the `q4_k_m` GGUF from `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF`. The file's SHA-256 is recorded in each run manifest.
- **On free hosted GPUs** for fine-tuning and GRPO, through `transformers`.

## Consequences

- **Pilot evidence of non-zero reward at initialisation now exists.** The B0 and B1 pilots (`docs/results.md`) show the base model produces some passing, mutation-killing suites. A full-split measurement is still outstanding.
- **Observed failure modes of this model are evidence for RQ3.** It often redefines the target function inside the test file despite being told not to, which the analyser flags as `target_mocked`. Long `parametrize` tables also run out of the token budget.
- **The CPU baseline is quantised (q4_k_m).** It is not numerically identical to the full-precision model used in training. Baseline comparisons must state which build produced them.
- **Contamination (viva Q11).** MBPP, HumanEval, the CPython standard library and `requests` are all very likely in the model's pre-training data. Results are reported per split, and generalisation claims rest on the out-of-distribution split while acknowledging that it bounds the problem rather than removes it (ADR-004).
