"""Kaggle task: GRPO smoke run with a VERIFIED checkpoint resume (FR-UI-03, FR-GR-12).

Leg 1 trains ``grpo.max_steps`` steps and checkpoints every ``save_steps``.
Leg 2 runs in a FRESH process - as a new Kaggle session would - resumes from
the last checkpoint and continues to ``resume_to_step``. The resume counts as
verified only if leg 2 starts after leg 1's last step and its restored
history matches what leg 1 logged.

This proves the machinery. It is NOT evidence that the model learned.
Outputs: /kaggle/working/grpo_smoke/{leg1.json, leg2.json, verdict.json, checkpoint-*}
"""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU: plain python, no DDP

from common import OUT, REPO, log, save_environment, setup, sh

# RLVR_GRPO_CONFIG picks another smoke config (e.g. grpo_smoke_cpu.yaml).
CONFIG = REPO / os.environ.get("RLVR_GRPO_CONFIG", "configs/training/grpo_smoke.yaml")
RUN = OUT / "grpo_smoke"


def leg(number: int) -> None:
    """One training leg, in this process. Called via ``--leg N`` from main()."""
    import yaml

    sys.path.insert(0, str(REPO / "src"))
    from rlvr_testgen.training.grpo import train

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    os.chdir(REPO)  # config paths are repository-relative
    if number == 1:
        result = train(config, output_dir=str(RUN), max_steps=int(config["grpo"]["max_steps"]))
    else:
        result = train(
            config,
            output_dir=str(RUN),
            max_steps=int(config["resume_to_step"]),
            resume_from_checkpoint=True,
        )
    (RUN / f"leg{number}.json").write_text(json.dumps(result, indent=2, default=str))
    log(f"leg {number}: global_step {result['global_step']}")


def _steps(history: list[dict[str, object]]) -> dict[int, dict[str, object]]:
    return {int(str(row["step"])): row for row in history if "loss" in row and "step" in row}


def main(local: bool = False) -> int:
    """``local``: run in the current environment (no installs), e.g. the CPU smoke."""
    if local:
        src = str(REPO / "src")
        env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
        OUT.mkdir(parents=True, exist_ok=True)
    else:
        env = setup(["trl", "peft"])
        env["CUDA_VISIBLE_DEVICES"] = "0"
        save_environment()
    sh(
        [sys.executable, "-c", "import torch, transformers, trl, peft; "
         "print('torch', torch.__version__, 'transformers', transformers.__version__, "
         "'trl', trl.__version__, 'peft', peft.__version__)"],
        check=False,
        env=env,
    )  # fmt: skip
    RUN.mkdir(parents=True, exist_ok=True)
    first = sh([sys.executable, __file__, "--leg", "1"], check=False, env=env)
    second = (
        sh([sys.executable, __file__, "--leg", "2"], check=False, env=env) if first == 0 else None
    )

    verdict: dict[str, object] = {"leg1_exit": first, "leg2_exit": second}
    checkpoints = sorted(p.name for p in RUN.glob("checkpoint-*"))
    verdict["checkpoints"] = checkpoints
    try:
        leg1 = json.loads((RUN / "leg1.json").read_text())
        leg2 = json.loads((RUN / "leg2.json").read_text())
    except (OSError, ValueError) as exc:
        verdict["resume_verified"] = False
        verdict["reason"] = f"a leg did not finish: {exc}"
    else:
        one, two = _steps(leg1["log_history"]), _steps(leg2["log_history"])
        last = max(one) if one else 0
        restored_match = all(two.get(s, {}).get("loss") == one[s].get("loss") for s in one)
        new_steps = sorted(s for s in two if s > last)
        verdict.update(
            {
                "leg1_final_step": leg1["global_step"],
                "leg2_final_step": leg2["global_step"],
                "leg2_new_steps": new_steps,
                "restored_history_matches_leg1": restored_match,
                "resume_verified": bool(
                    leg2["global_step"] > leg1["global_step"]
                    and new_steps
                    and new_steps[0] == last + 1
                    and restored_match
                ),
                "measurement_failures": [
                    leg1["measurement_failures"],
                    leg2["measurement_failures"],
                ],
                "sandbox": leg2["sandbox"],
                "note": "smoke run: evidence the loop and resume work, NOT that the model learned",
            }
        )
    (RUN / "verdict.json").write_text(json.dumps(verdict, indent=2))
    log(json.dumps(verdict, indent=2))
    return 0 if verdict.get("resume_verified") else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--leg":
        leg(int(sys.argv[2]))
        raise SystemExit(0)
    raise SystemExit(main(local="--local" in sys.argv))
