"""Backend-agnostic text generation (SRS M10, FR-BL-01 to FR-BL-05, FR-SW-05).

Three backends, all behind :class:`Generator`:

``StubGenerator``
    Deterministic canned completions. Used by the integration test and by
    smoke runs; never reported as a model result.
``LlamaCppServerGenerator``
    A local ``llama-server`` (llama.cpp, free, CPU) serving a GGUF build of
    ``Qwen2.5-Coder-1.5B-Instruct``. Uses the server's OpenAI-compatible chat
    endpoint, so the chat template embedded in the GGUF is applied by the
    server - the same template at every call (FR-SW-05).
``TransformersGenerator``
    Hugging Face ``transformers`` for free hosted GPUs (Kaggle, Colab). Imported
    lazily so the base install stays free of ML dependencies.

Every backend records decoding parameters and token counts with each
completion, because comparisons must be matched on inference budget
(FR-BL-03, FR-BL-05, FR-EV-04).
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

Message = Mapping[str, str]


@dataclass(frozen=True, slots=True)
class DecodingConfig:
    """Identical across every configuration compared (FR-BL-03)."""

    temperature: float
    top_p: float
    max_new_tokens: int
    seed: int
    stop: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["stop"] = list(self.stop)
        return payload


@dataclass(frozen=True, slots=True)
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    finish_reason: str
    sample_seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GenerationError(RuntimeError):
    """The backend failed to produce a completion (not a model-quality signal)."""


class Generator(ABC):
    """Produces ``n`` completions for a chat-formatted prompt."""

    backend: str = "abstract"

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Identity of the model and backend, recorded in every run manifest."""

    @abstractmethod
    def generate(
        self, messages: Sequence[Message], n: int, decoding: DecodingConfig
    ) -> list[Generation]:
        """Return ``n`` completions. Sample ``i`` uses seed ``decoding.seed + i``."""


class StubGenerator(Generator):
    """Deterministic completions from a function of the prompt.

    The default responder returns a fixed suite; tests pass their own.
    """

    backend = "stub"

    def __init__(self, responder: Callable[[Sequence[Message], int], str] | None = None) -> None:
        self.responder = responder or (
            lambda _messages, _i: "```python\ndef test_x():\n    assert True\n```"
        )

    def describe(self) -> dict[str, Any]:
        return {"backend": self.backend, "model": "stub", "note": "not a language model"}

    def generate(
        self, messages: Sequence[Message], n: int, decoding: DecodingConfig
    ) -> list[Generation]:
        prompt_tokens = sum(len(m["content"].split()) for m in messages)
        outputs = []
        for i in range(n):
            text = self.responder(messages, i)
            outputs.append(
                Generation(text, prompt_tokens, len(text.split()), 0.0, "stop", decoding.seed + i)
            )
        return outputs


class LlamaCppServerGenerator(Generator):
    """A local llama.cpp ``llama-server`` speaking the OpenAI chat API."""

    backend = "llama.cpp-server"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8089",
        *,
        model_path: str | None = None,
        timeout_s: float = 900.0,
        retries: int = 2,
        parallel: int = 1,
        lora: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.lora = list(lora) if lora else None
        self.model_path = model_path
        self.parallel = parallel
        self.timeout_s = timeout_s
        self.retries = retries

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    data = json.loads(response.read().decode("utf-8"))
                    return data if isinstance(data, dict) else {}
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                last = exc
                time.sleep(2 * (attempt + 1))
        raise GenerationError(f"llama-server request failed: {last}")

    def _get(self, path: str) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.base_url}{path}", timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
                return data if isinstance(data, dict) else {"data": data}
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            return {"error": str(exc)}

    def describe(self) -> dict[str, Any]:
        props = self._get("/props")
        models = self._get("/v1/models")
        template = str(props.get("chat_template", ""))
        info: dict[str, Any] = {
            "backend": self.backend,
            "base_url": self.base_url,
            "model_path": self.model_path,
            "server_models": models.get("data"),
            "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest()
            if template
            else None,
            "build_info": props.get("build_info"),
        }
        if self.model_path:
            info["model_sha256"] = _file_sha256(self.model_path)
        return info

    def _one(self, messages: Sequence[Message], decoding: DecodingConfig, seed: int) -> Generation:
        started = time.perf_counter()
        data = self._post(
            "/v1/chat/completions",
            {
                "messages": [dict(m) for m in messages],
                "temperature": decoding.temperature,
                "top_p": decoding.top_p,
                "max_tokens": decoding.max_new_tokens,
                "seed": seed,
                "stop": list(decoding.stop) or None,
                "cache_prompt": False,
                **({"lora": self.lora} if self.lora else {}),
            },
        )
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return Generation(
            text=str((choice.get("message") or {}).get("content") or ""),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            seconds=time.perf_counter() - started,
            finish_reason=str(choice.get("finish_reason") or ""),
            sample_seed=seed,
        )

    def generate(
        self, messages: Sequence[Message], n: int, decoding: DecodingConfig
    ) -> list[Generation]:
        return [self._one(messages, decoding, decoding.seed + i) for i in range(n)]

    def generate_batch(
        self, prompts: Sequence[Sequence[Message]], n: int, decoding: DecodingConfig, seed: int
    ) -> list[list[dict[str, Any]]]:
        """eval.batch phase 1: every (prompt, sample) request in flight at once,
        up to the server's ``--parallel`` slots.

        Sample ``i`` uses seed ``decoding.seed + i`` - the interactive path's
        seeding - not the batch seed, so a task gets the same seeds whichever
        path generates it. (Batched decoding can still differ numerically.)
        """
        del seed
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=max(1, self.parallel)) as pool:
            futures = [
                [pool.submit(self._one, messages, decoding, decoding.seed + i) for i in range(n)]
                for messages in prompts
            ]
            return [[f.result().to_dict() for f in row] for row in futures]


class TransformersGenerator(Generator):  # pragma: no cover - needs the `train` extras and a GPU
    """Hugging Face transformers backend for free hosted GPUs.

    The chat template comes from the tokenizer of the configured model and is
    the one the trainer uses, so evaluation and training share it (FR-SW-05).
    """

    backend = "transformers"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        revision: str | None = None,
        *,
        adapters: Sequence[str] = (),
    ) -> None:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
        )

        from rlvr_testgen.models.resolve import describe_source, native_bf16, resolve_model

        self.model_id = model_id
        self.revision = revision
        self.adapters = list(adapters)
        self.source = describe_source(model_id)
        source = resolve_model(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
        # The free T4 has no native bfloat16: use float16 there. One device
        # per process - run one process per GPU instead of sharding a 1.5B model.
        cuda = torch.cuda.is_available()
        self.dtype = (torch.bfloat16 if native_bf16() else torch.float16) if cuda else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            source,
            revision=revision,
            dtype=self.dtype,
            device_map={"": 0} if cuda else None,
        )
        if self.adapters:
            # A trained policy. Merged IN ORDER: B3/B4 trained a fresh LoRA on
            # top of the merged B2 adapters, so their chain is [B2, B3].
            from peft import PeftModel

            for path in self.adapters:
                self.model = PeftModel.from_pretrained(self.model, path).merge_and_unload()
        self.model.eval()

    def describe(self) -> dict[str, Any]:
        template = str(getattr(self.tokenizer, "chat_template", "") or "")
        return {
            "backend": self.backend,
            "model": self.model_id,
            "revision": self.revision,
            "source": self.source,
            "adapters": self.adapters,
            "adapters_sha256": [
                _file_sha256(str(Path(path) / "adapter_model.safetensors"))
                for path in self.adapters
            ],
            "dtype": str(self.dtype),
            "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        }

    def generate(
        self, messages: Sequence[Message], n: int, decoding: DecodingConfig
    ) -> list[Generation]:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            [dict(m) for m in messages], tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = []
        for i in range(n):
            seed = decoding.seed + i
            torch.manual_seed(seed)
            started = time.perf_counter()
            tokens = self.model.generate(
                **inputs,
                do_sample=decoding.temperature > 0,
                temperature=max(decoding.temperature, 1e-5),
                top_p=decoding.top_p,
                max_new_tokens=decoding.max_new_tokens,
            )
            new = tokens[0][inputs["input_ids"].shape[1] :]
            outputs.append(
                Generation(
                    text=self.tokenizer.decode(new, skip_special_tokens=True),
                    prompt_tokens=int(inputs["input_ids"].shape[1]),
                    completion_tokens=int(new.shape[0]),
                    seconds=time.perf_counter() - started,
                    finish_reason="length" if new.shape[0] >= decoding.max_new_tokens else "stop",
                    sample_seed=seed,
                )
            )
        return outputs

    def generate_batch(
        self, prompts: Sequence[Sequence[Message]], n: int, decoding: DecodingConfig, seed: int
    ) -> list[list[dict[str, Any]]]:
        """Many prompts x n samples in one padded batch (eval.batch phase 1)."""
        import torch

        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        texts = [
            self.tokenizer.apply_chat_template(
                [dict(m) for m in messages], tokenize=False, add_generation_prompt=True
            )
            for messages in prompts
        ]
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.model.device)
        torch.manual_seed(seed)
        started = time.perf_counter()
        with torch.no_grad():
            tokens = self.model.generate(
                **inputs,
                do_sample=decoding.temperature > 0,
                temperature=max(decoding.temperature, 1e-5),
                top_p=decoding.top_p,
                max_new_tokens=decoding.max_new_tokens,
                num_return_sequences=n,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed = (time.perf_counter() - started) / max(1, len(prompts) * n)
        width = inputs["input_ids"].shape[1]
        prompt_lengths = inputs["attention_mask"].sum(dim=1).tolist()
        results: list[list[dict[str, Any]]] = []
        for p in range(len(prompts)):
            samples = []
            for i in range(n):
                new = tokens[p * n + i][width:]
                new = new[new != self.tokenizer.pad_token_id]
                samples.append(
                    Generation(
                        text=self.tokenizer.decode(new, skip_special_tokens=True),
                        prompt_tokens=int(prompt_lengths[p]),
                        completion_tokens=int(new.shape[0]),
                        seconds=elapsed,
                        finish_reason="length"
                        if new.shape[0] >= decoding.max_new_tokens
                        else "stop",
                        sample_seed=seed,
                    ).to_dict()
                )
            results.append(samples)
        return results


def _file_sha256(path: str) -> str | None:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()
