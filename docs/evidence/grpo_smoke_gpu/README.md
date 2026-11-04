# GRPO GPU smoke run on the project model (4 Nov 2026)

`configs/training/grpo_smoke.yaml`: Qwen2.5-Coder-1.5B-Instruct on a free Kaggle Tesla T4 (fp16), 16 examples, 256-token completions, code commit `5a9afea`. Leg 1 trained steps 1–4. Leg 2, in a fresh process, resumed from checkpoint 4 and trained steps 5–6, with the history restored identically (`verdict.json`).

- **Step time:** about 20 s (17–23 s).
- **Measurement failures:** 0 (scored by the process sandbox).
- **Reward:** non-zero, with non-zero within-group spread at every step.

This is evidence that the machinery works on the real model and hardware. It is not evidence of learning: six steps cannot show that.

**Bug this run found:** `torch.cuda.is_bf16_supported()` counts software emulation and reports True on a T4 (compute capability 7.5), and training then raises at the first forward pass. `models/resolve.py:native_bf16` checks for native support, so a T4 now uses fp16.
