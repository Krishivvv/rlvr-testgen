# Runbook: local inference, evaluation, and (future) training

Everything here uses free tools only: llama.cpp, Docker Desktop, a free Kaggle or Colab GPU, and no paid APIs. **No training run has been executed yet.** The training sections are the procedure to follow, written against code that has been unit-tested on CPU only.

## 1. Local CPU inference (used for the B0/B1 pilots)

1. Download llama.cpp's Windows CPU build (`llama-<build>-bin-win-cpu-x64.zip`, GitHub releases of `ggml-org/llama.cpp`) and the model `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` from the Hugging Face repository `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF`. Both are free and need no account. In the pilot the file's SHA-256 was `cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046`.
2. Start the server:
   ```
   llama-server.exe --model qwen2.5-coder-1.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8089 --ctx-size 4096 --threads 4 --parallel 1 --no-webui
   ```
   Measured on the development laptop: about 15 tokens/s.
3. Start Docker Desktop. The verifier needs it.

## 2. Evaluation

```bash
uv run python scripts/run_eval.py configs/eval/b0_pilot.yaml --smoke    # 1 task per split, 2 samples
uv run python scripts/run_eval.py configs/eval/b0_pilot.yaml            # the pilot
uv run python scripts/run_eval.py configs/eval/b0_pilot.yaml --resume experiments/runs/<run_id>
```

- Records are appended per sample to `experiments/runs/<run_id>/records.jsonl`. An interrupted run loses at most one sample. `--resume` refuses a run directory written under a different configuration.
- `summary.json` holds the Appendix D metrics per split: mean and standard deviation over tasks, pass@1 and pass@5.
- **Full-split run:** copy the config and set `tasks_per_split: null`. On this CPU that takes days; use a GPU and `generator.backend: transformers`.

## 2a. Free hosted GPUs: Kaggle (primary) and Colab (backup)

Neither host has Docker. Every run there scores with the **process sandbox** (ADR-007, SRS A1 degraded isolation). Its isolation report is saved with every result. Check `kaggle quota` first: the free tier gives 30 GPU hours a week. Never enable paid compute.

1. **Package the code** as a private dataset. Kernels cannot clone the private GitHub repository.
   ```bash
   python scripts/package_kaggle.py                            # dist/kaggle/dataset/
   kaggle datasets create -p dist/kaggle/dataset               # first time; private by default
   kaggle datasets version -p dist/kaggle/dataset -m "<commit>" # afterwards
   ```
   The archive holds every tracked file, the processed splits, pinned sandbox wheels, and `SOURCE_REVISION.json` (the commit, which run manifests record).
2. **Push a kernel**, in this order:
   ```bash
   python scripts/push_kaggle.py sandbox-check --push     # CPU: the sandbox suites ON Kaggle
   python scripts/push_kaggle.py baselines-smoke --push   # GPU: 1 task/split, end to end
   python scripts/push_kaggle.py baselines-full --push    # GPU: full-split B0 and B1
   python scripts/push_kaggle.py grpo-smoke --push        # GPU: GRPO smoke + verified resume
   kaggle kernels status krishivvv/rlvr-<name>
   kaggle kernels output krishivvv/rlvr-<name> -p <local dir>
   ```
   A baselines session that runs out of time keeps what it finished. Re-push with `--resume-from krishivvv/rlvr-baselines-full` to attach the previous output and continue.
3. **Training on the GPU**, in this order. Each push needs a phone-verified Kaggle account; on an unverified account the tasks refuse to run on CPU.
   ```bash
   python scripts/push_kaggle.py grpo-smoke --push                     # smoke + verified resume
   python scripts/push_kaggle.py sft-b2 --push                         # B2: SFT dataset, then adapters
   python scripts/push_kaggle.py grpo-train --task-args "grpo_b3 --seed 1"        --slug rlvr-b3-seed1 --resume-from krishivvv/rlvr-sft-b2 --push
   python scripts/push_kaggle.py grpo-train --task-args "grpo_b4 --seed 1"        --slug rlvr-b4-seed1 --resume-from krishivvv/rlvr-sft-b2 --push
   ```
   - GRPO stops itself, with a checkpoint, at a 10.5-hour session budget. To continue, re-push with `--resume-from krishivvv/rlvr-sft-b2 krishivvv/rlvr-b3-seed1`.
   - Monitor alerts are saved as `alerts.json` next to the run.
   - Repeat with seeds 2 and 3 (FR-EV-05).
4. **Colab:** `notebooks/colab_runs.ipynb` runs the same task scripts. Upload the archive from step 1.
5. **Batched evaluation** (`scripts/run_eval_batch.py`) is the GPU path. Phase 1 generates many prompts per batch; phase 2 scores in parallel with one sandbox user per worker. It writes the same records as `run_eval.py`. The phases can run on different hosts: generate on the GPU, then score with Docker on the laptop using `--phase score`.

## 3. Reward-hacking incidence of a run

```python
from rlvr_testgen.analysis.hacking import incidence_from_run

incidence_from_run("experiments/runs/<run_id>")
```

## 4. Supervised fine-tuning (B2) — not yet run

1. Build the quality-filtered dataset (needs Docker):
   ```bash
   uv run python scripts/build_sft_dataset.py --smoke     # 20 tasks first
   uv run python scripts/build_sft_dataset.py             # all of MBPP training
   ```
2. On Kaggle (free GPU; check your weekly quota first): install `unsloth`, `trl`, `transformers` and `datasets`, clone the repository, and train with `configs/training/sft_b2.yaml`. Use the **same prompt template** at training and evaluation (FR-SW-05).
3. Evaluate the adapters with the same harness: `generator.backend: transformers`.

## 5. GRPO (B3) and the ablation (B4) — not yet run

1. **Smoke first** (FR-UI-03, FR-GR-12): `configs/training/grpo_b3.yaml` ships with `smoke: true` (20 examples). Check all of the following:
   - rewards are non-zero;
   - within-group reward standard deviation is above zero;
   - peak GPU memory is under 14 GB.
2. **Checkpoints** go to storage that survives the session (`training/checkpointing.py`). **Deliberately kill a session and resume** before trusting a long run (FR-CK-07). Resuming under a changed configuration is refused by design.
3. **Monitor every step** with `training/monitor.py` (`configs/training/monitor.yaml`):

   | Signal | Action |
   | ------ | ------ |
   | `exploration_collapse` | **Halt.** The group-relative advantage is zero. |
   | `kl_explosion` | **Halt.** Lower the learning rate or raise `beta`. |
   | `flat_reward` | Investigate the reward breakdown before spending more quota. |
   | `reward_hacking` (total reward rising, mutation flat) | **Keep running and retain the window's completions.** This is RQ3 evidence. |

4. **B4** is `configs/training/grpo_b4.yaml`: identical except `reward: configs/reward/coverage_ablation.yaml` (mutation weight 0).
5. Run three seeds per configuration (FR-EV-05). Report every seed, not the best one.

## 6. Generating tests for your own file (serving, CLI form)

```bash
uv run python scripts/generate_tests.py path/to/module.py function_name
```

This prints the generated suite, then its measured branch coverage and mutation score, with the catalogue caveat (FR-UI-06).
