"""Rewrite a PEFT LoRA adapter as a GGUF LoRA file for ``llama-server`` (ADR-009).

A change of file format only: the tensors are copied byte for byte under the names
llama.cpp expects. Anything unexpected in the adapter is refused, not guessed at,
because a silently wrong conversion would look like a badly behaved policy.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GGUF_VERSION = 3
ALIGNMENT = 32
_TYPE_UINT32 = 4
_TYPE_FLOAT32 = 6
_TYPE_STRING = 8
_TENSOR_F32 = 0

_NAME = re.compile(
    r"^base_model\.model\.model\.layers\.(\d+)\.self_attn\."
    r"(q|k|v|o)_proj\.lora_(A|B)\.weight$"
)
_ATTENTION = {"q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output"}


class AdapterError(ValueError):
    """The adapter is not something this converter can represent faithfully."""


@dataclass(frozen=True, slots=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    data: bytes


def gguf_name(peft_name: str) -> str:
    match = _NAME.match(peft_name)
    if match is None:
        raise AdapterError(f"Unexpected tensor: {peft_name}")
    layer, attention, side = match.groups()
    return f"blk.{layer}.{_ATTENTION[attention]}.weight.lora_{side.lower()}"


def _check_config(config: dict[str, Any]) -> None:
    required = {
        "peft_type": "LORA",
        "use_dora": False,
        "use_rslora": False,
        "fan_in_fan_out": False,
        "bias": "none",
    }
    for key, expected in required.items():
        if config.get(key, expected) != expected:
            raise AdapterError(f"Unsupported adapter setting: {key}={config.get(key)!r}")
    if config.get("modules_to_save"):
        raise AdapterError("Adapters with modules_to_save are not supported")
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        raise AdapterError("Adapters with per-module rank or alpha are not supported")
    if not config.get("r") or not config.get("lora_alpha"):
        raise AdapterError("The adapter config has no rank or alpha")


def read_adapter(directory: Path) -> tuple[dict[str, Any], list[Tensor]]:
    """The adapter's config, and its tensors under their GGUF names, sorted."""
    config: dict[str, Any] = json.loads(
        (directory / "adapter_config.json").read_text(encoding="utf-8")
    )
    _check_config(config)
    raw = (directory / "adapter_model.safetensors").read_bytes()
    header_size = struct.unpack("<Q", raw[:8])[0]
    header: dict[str, Any] = json.loads(raw[8 : 8 + header_size])
    header.pop("__metadata__", None)
    base = 8 + header_size
    tensors = []
    for peft_name, info in header.items():
        if info["dtype"] != "F32":
            raise AdapterError(f"Unsupported tensor type {info['dtype']} in {peft_name}")
        start, end = info["data_offsets"]
        tensors.append(
            Tensor(gguf_name(peft_name), tuple(info["shape"]), raw[base + start : base + end])
        )
    if not tensors:
        raise AdapterError("The adapter has no tensors")
    tensors.sort(key=lambda tensor: tensor.name)
    _check_pairs(tensors, int(config["r"]))
    return config, tensors


def _check_pairs(tensors: list[Tensor], rank: int) -> None:
    by_name = {tensor.name: tensor for tensor in tensors}
    for tensor in tensors:
        stem, side = tensor.name.rsplit("_", 1)
        partner = "b" if side == "a" else "a"
        if f"{stem}_{partner}" not in by_name:
            raise AdapterError(f"{tensor.name} has no lora_{partner} partner")
        rank_axis = tensor.shape[0] if side == "a" else tensor.shape[1]
        if rank_axis != rank:
            raise AdapterError(f"{tensor.name} has shape {tensor.shape}, not rank {rank}")


def _string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pad(size: int) -> int:
    return (ALIGNMENT - size % ALIGNMENT) % ALIGNMENT


def to_gguf(
    config: dict[str, Any], tensors: list[Tensor], *, architecture: str, name: str
) -> bytes:
    """A GGUF v3 file holding the adapter. Dimensions are stored reversed, as ggml orders them."""
    fields: list[tuple[str, int, bytes]] = [
        ("general.architecture", _TYPE_STRING, _string(architecture)),
        ("general.type", _TYPE_STRING, _string("adapter")),
        ("general.name", _TYPE_STRING, _string(name)),
        ("general.alignment", _TYPE_UINT32, struct.pack("<I", ALIGNMENT)),
        ("adapter.type", _TYPE_STRING, _string("lora")),
        ("adapter.lora.alpha", _TYPE_FLOAT32, struct.pack("<f", float(config["lora_alpha"]))),
    ]
    head = bytearray(b"GGUF")
    head += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(fields))
    for key, kind, value in fields:
        head += _string(key) + struct.pack("<I", kind) + value
    offset = 0
    for tensor in tensors:
        head += _string(tensor.name) + struct.pack("<I", len(tensor.shape))
        for dimension in reversed(tensor.shape):
            head += struct.pack("<Q", dimension)
        head += struct.pack("<IQ", _TENSOR_F32, offset)
        offset += len(tensor.data) + _pad(len(tensor.data))
    head += b"\0" * _pad(len(head))
    body = bytearray()
    for tensor in tensors:
        body += tensor.data + b"\0" * _pad(len(tensor.data))
    return bytes(head + body)


def convert(directory: Path, output: Path, *, architecture: str = "qwen2") -> int:
    """Convert one adapter directory. Returns the number of tensors written."""
    config, tensors = read_adapter(directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(to_gguf(config, tensors, architecture=architecture, name=output.stem))
    return len(tensors)
