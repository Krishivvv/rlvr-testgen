"""Prompt templates for test generation (SRS M10, FR-BL-01, FR-BL-02).

Templates live in ``configs/prompts/*.yaml``, never in code. A few-shot
template names its exemplars by task id; they must come from the training
split only (FR-BL-02), and they are excluded from the tasks evaluated.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rlvr_testgen.data.schema import TestGenExample

TRAINING_SPLIT = "mbpp"


class PromptError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    name: str
    system: str
    user: str
    exemplar_ids: tuple[str, ...]

    @classmethod
    def from_yaml(cls, path: str | Path) -> PromptTemplate:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        prompt = raw.get("prompt") if isinstance(raw, dict) else None
        if not isinstance(prompt, dict):
            raise PromptError(f"{path}: expected a top-level 'prompt' mapping")
        return cls(
            name=str(prompt["name"]),
            system=str(prompt["system"]),
            user=str(prompt["user"]),
            exemplar_ids=tuple(str(i) for i in prompt.get("exemplars") or ()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "system": self.system,
            "user": self.user,
            "exemplars": list(self.exemplar_ids),
        }

    @property
    def digest(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def resolve_exemplars(self, training: Mapping[str, TestGenExample]) -> list[TestGenExample]:
        exemplars = []
        for example_id in self.exemplar_ids:
            example = training.get(example_id)
            if example is None:
                raise PromptError(f"exemplar {example_id!r} not found in the training split")
            if example.source != TRAINING_SPLIT:
                raise PromptError(f"exemplar {example_id!r} is not from the training split")
            if not example.reference_tests:
                raise PromptError(f"exemplar {example_id!r} has no reference tests")
            exemplars.append(example)
        return exemplars

    def render_user(self, example: TestGenExample) -> str:
        return self.user.format(
            function_name=example.function_name,
            function_code=example.function_code.strip(),
        )

    def messages(
        self, example: TestGenExample, exemplars: Sequence[TestGenExample] = ()
    ) -> list[dict[str, str]]:
        """Chat messages for ``example``, with exemplar turns before it."""
        messages = [{"role": "system", "content": self.system.strip()}]
        for shot in exemplars:
            messages.append({"role": "user", "content": self.render_user(shot)})
            messages.append(
                {
                    "role": "assistant",
                    "content": f"```python\n{(shot.reference_tests or '').strip()}\n```",
                }
            )
        messages.append({"role": "user", "content": self.render_user(example)})
        return messages
