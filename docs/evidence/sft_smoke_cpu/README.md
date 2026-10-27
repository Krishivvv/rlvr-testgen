# B2 SFT CPU smoke: first execution of `training/sft.py:train_sft` (27 Oct 2026)

1. `scripts/build_sft_dataset.py --smoke` scored the first 20 MBPP reference suites in the Docker sandbox. It kept 18 at reward ≥ 0.80; the mean reward was 0.934 (`sft_smoke_stats.json`).
2. `scripts/train_sft.py --config configs/training/sft_smoke_cpu.yaml --smoke` trained LoRA adapters on 8 of them for 4 steps. It used Qwen2.5-Coder-0.5B-Instruct, fp32, on the laptop CPU, with loss on the completion (the test suite) only (`train_log.json`).
3. GRPO was then **warm-started from those adapters** (FR-GR-05): base model loaded, SFT adapters merged, fresh LoRA trained. It ran 2 steps, resumed in a fresh process and ran step 3, with the history restored identically and 0 measurement failures (`../grpo_smoke_cpu/warm_start_from_sft/verdict.json`).

This is machinery evidence for the whole B2 → B3 chain. It is **not** a B2 or B3 result: the model is the 0.5B sibling, there are 8 examples, and a few steps were run.
