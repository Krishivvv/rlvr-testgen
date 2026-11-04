"""Supervised fine-tuning, baseline B2 (SRS M11, FR-SF-01 to FR-SF-04).

Trains LoRA adapters on the quality-filtered reference suites written by
``scripts/build_sft_dataset.py``. Each record is a chat: the evaluation
prompt (system + user, the SAME template the evaluation uses, FR-SW-05) and
the reference suite as the assistant turn. It is converted to TRL's
prompt-completion form, so the loss falls on the test suite only, never on
the prompt.

The pure conversion is tested on CPU; :func:`train_sft` needs the ``train``
stack (torch, transformers, trl, peft) and is exercised by the smoke runs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rlvr_testgen.models.resolve import native_bf16
from rlvr_testgen.training.grpo import precision_flags


class SFTDataError(ValueError):
    """A record that cannot be trained on."""


def to_prompt_completion(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Split each chat into prompt (every turn before the last) and completion
    (the final assistant turn). Rejects records that do not end with one."""
    rows = []
    for record in records:
        messages = list(record.get("messages") or [])
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            msg = f"record {record.get('id')!r} does not end with an assistant turn"
            raise SFTDataError(msg)
        if any(m.get("role") == "assistant" for m in messages[:-1]):
            msg = f"record {record.get('id')!r} has an assistant turn inside the prompt"
            raise SFTDataError(msg)
        rows.append(
            {
                "id": record.get("id"),
                "prompt": [dict(m) for m in messages[:-1]],
                "completion": [dict(messages[-1])],
            }
        )
    return rows


def load_records(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def train_sft(
    config: Mapping[str, Any],
    dataset_path: str | Path,
    *,
    output_dir: str,
    smoke: bool = False,
    resume_from_checkpoint: str | bool | None = None,
) -> dict[str, Any]:  # pragma: no cover - requires the `train` stack
    """Train B2 adapters. ``config`` is the ``sft:`` mapping of sft_b2.yaml."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    rows = to_prompt_completion(load_records(dataset_path))
    training = dict(config["training"])
    max_steps = -1
    if smoke:
        rows = rows[: int(config["smoke"]["examples"])]
        max_steps = int(config["smoke"]["max_steps"])
    cuda = torch.cuda.is_available()
    bf16 = native_bf16()
    dtype = (torch.bfloat16 if bf16 else torch.float16) if cuda else torch.float32
    from rlvr_testgen.models.resolve import resolve_model

    base = resolve_model(str(config["base_model"]))
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=dtype, device_map={"": 0} if cuda else None
    )
    args = SFTConfig(
        output_dir=output_dir,
        learning_rate=float(training["learning_rate"]),
        num_train_epochs=float(training["num_train_epochs"]),
        max_steps=max_steps,
        per_device_train_batch_size=int(training["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        max_length=int(training["max_seq_length"]),
        seed=int(training["seed"]),
        save_steps=int(config["checkpoint_every_steps"]),
        logging_steps=1,
        report_to="none",
        **precision_flags(str(config.get("precision", "auto")), cuda=cuda, bf16_supported=bf16),
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(
            [{k: r[k] for k in ("prompt", "completion")} for r in rows]
        ),
        processing_class=tokenizer,
        peft_config=LoraConfig(task_type="CAUSAL_LM", **config["lora"]),
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(str(Path(output_dir) / "adapters"))
    return {
        "examples": len(rows),
        "global_step": int(trainer.state.global_step),
        "log_history": list(trainer.state.log_history),
        "adapters": str(Path(output_dir) / "adapters"),
    }
