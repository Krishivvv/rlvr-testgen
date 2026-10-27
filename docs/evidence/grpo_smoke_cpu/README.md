# GRPO CPU smoke run: first execution of `training/grpo.py:train` (27 Oct 2026)

`kaggle/tasks/grpo_smoke.py --local` with `configs/training/grpo_smoke_cpu.yaml`, run on the development laptop with no GPU (versions in `versions.txt`).

| Step | Reward (mean) | Within-group std | KL | Mean completion length |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.112 | 0.225 | 0.0 | 148 |
| 2 | 0.142 | 0.157 | 1.3e-7 | 107 |
| 3 (after resume) | 0.075 | 0.050 | 5.6e-9 | 128 |

Verdict (`verdict.json`):
- leg 1 trained steps 1–2 and saved checkpoints 1 and 2;
- leg 2, in a **fresh process**, resumed from checkpoint 2, trained step 3, and restored the step 1–2 history exactly;
- 0 measurement failures; reward scored in the Docker sandbox.

**What this shows:**
- the TRL `GRPOTrainer` + PEFT LoRA wiring runs end to end;
- the composite reward produces non-zero reward with non-zero within-group spread, so GRPO's group-relative advantage is not degenerate;
- checkpoint resume works.

**What it does not show:**
- **Learning:** three steps on eight examples cannot show it.
- **Behaviour of the project model:** it uses Qwen2.5-Coder-**0.5B**-Instruct, because the 1.5B model in fp32 does not fit 8 GB RAM.
- **GPU memory or throughput.** The GPU smoke (`grpo_smoke.yaml`, needs a phone-verified Kaggle account or Colab) is still required before any long run.
