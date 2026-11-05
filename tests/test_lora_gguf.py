"""The adapter converter: tensors unchanged, names and layout as llama.cpp expects.

Reads the output back with a small parser written for the test, so a wrong header or
offset fails here rather than as a subtly different policy on the demo laptop.
"""

import json
import struct
from pathlib import Path
from typing import Any

import pytest

from rlvr_testgen.serving.lora_gguf import AdapterError, convert, gguf_name

PREFIX = "base_model.model.model.layers"
CONFIG = {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "bias": "none", "use_dora": False}


def write_adapter(directory: Path, tensors: dict[str, Any], config: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    blob = b""
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [len(blob), len(blob) + len(data)],
        }
        blob += data
    encoded = json.dumps(header).encode()
    (directory / "adapter_model.safetensors").write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + blob
    )


def floats(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def small_adapter() -> dict[str, Any]:
    return {
        f"{PREFIX}.3.self_attn.o_proj.lora_A.weight": ("F32", [2, 3], floats(*range(6))),
        f"{PREFIX}.3.self_attn.o_proj.lora_B.weight": ("F32", [3, 2], floats(*range(10, 16))),
    }


def read_gguf(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], bytes]:
    raw = path.read_bytes()
    assert raw[:4] == b"GGUF"
    version, tensor_count, field_count = struct.unpack_from("<IQQ", raw, 4)
    assert version == 3
    position = 24

    def string() -> str:
        nonlocal position
        size = struct.unpack_from("<Q", raw, position)[0]
        position += 8
        text = raw[position : position + size].decode()
        position += size
        return text

    fields: dict[str, Any] = {}
    for _ in range(field_count):
        key = string()
        kind = struct.unpack_from("<I", raw, position)[0]
        position += 4
        if kind == 8:
            fields[key] = string()
        elif kind == 6:
            fields[key] = struct.unpack_from("<f", raw, position)[0]
            position += 4
        else:
            assert kind == 4
            fields[key] = struct.unpack_from("<I", raw, position)[0]
            position += 4
    tensors = {}
    for _ in range(tensor_count):
        name = string()
        dimensions = struct.unpack_from("<I", raw, position)[0]
        position += 4
        shape = struct.unpack_from(f"<{dimensions}Q", raw, position)
        position += 8 * dimensions
        kind, offset = struct.unpack_from("<IQ", raw, position)
        position += 12
        tensors[name] = {"shape": shape, "type": kind, "offset": offset}
    position += (32 - position % 32) % 32
    return fields, tensors, raw[position:]


class TestConvert:
    def test_tensors_arrive_unchanged_under_the_llama_names(self, tmp_path: Path) -> None:
        write_adapter(tmp_path / "in", small_adapter(), CONFIG)
        assert convert(tmp_path / "in", tmp_path / "out.gguf") == 2

        fields, tensors, data = read_gguf(tmp_path / "out.gguf")
        assert fields["general.type"] == "adapter"
        assert fields["adapter.type"] == "lora"
        assert fields["general.architecture"] == "qwen2"
        assert fields["adapter.lora.alpha"] == 4.0

        a = tensors["blk.3.attn_output.weight.lora_a"]
        b = tensors["blk.3.attn_output.weight.lora_b"]
        assert a["shape"] == (3, 2)  # ggml orders dimensions the other way round
        assert b["shape"] == (2, 3)
        assert a["type"] == b["type"] == 0
        assert a["offset"] % 32 == 0
        assert b["offset"] % 32 == 0
        assert data[a["offset"] : a["offset"] + 24] == floats(*range(6))
        assert data[b["offset"] : b["offset"] + 24] == floats(*range(10, 16))

    @pytest.mark.parametrize(
        ("attention", "expected"),
        [("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output")],
    )
    def test_names(self, attention: str, expected: str) -> None:
        name = f"{PREFIX}.12.self_attn.{attention}_proj.lora_B.weight"
        assert gguf_name(name) == f"blk.12.{expected}.weight.lora_b"


class TestRefusals:
    """A silently wrong conversion would look like a badly behaved policy."""

    @pytest.mark.parametrize(
        "bad",
        [
            {"peft_type": "LOHA"},
            {"use_dora": True},
            {"use_rslora": True},
            {"fan_in_fan_out": True},
            {"bias": "all"},
            {"modules_to_save": ["lm_head"]},
            {"rank_pattern": {"x": 4}},
            {"r": 0},
        ],
    )
    def test_settings_it_cannot_represent(self, tmp_path: Path, bad: dict[str, Any]) -> None:
        write_adapter(tmp_path / "in", small_adapter(), {**CONFIG, **bad})
        with pytest.raises(AdapterError):
            convert(tmp_path / "in", tmp_path / "out.gguf")
        assert not (tmp_path / "out.gguf").exists()

    def test_a_tensor_it_does_not_recognise(self, tmp_path: Path) -> None:
        tensors = {"base_model.model.lm_head.lora_A.weight": ("F32", [2, 3], floats(*range(6)))}
        write_adapter(tmp_path / "in", tensors, CONFIG)
        with pytest.raises(AdapterError, match="Unexpected tensor"):
            convert(tmp_path / "in", tmp_path / "out.gguf")

    def test_half_a_pair(self, tmp_path: Path) -> None:
        tensors = small_adapter()
        tensors.pop(f"{PREFIX}.3.self_attn.o_proj.lora_B.weight")
        write_adapter(tmp_path / "in", tensors, CONFIG)
        with pytest.raises(AdapterError, match="partner"):
            convert(tmp_path / "in", tmp_path / "out.gguf")

    def test_the_wrong_rank(self, tmp_path: Path) -> None:
        write_adapter(tmp_path / "in", small_adapter(), {**CONFIG, "r": 5})
        with pytest.raises(AdapterError, match="rank"):
            convert(tmp_path / "in", tmp_path / "out.gguf")

    def test_another_tensor_type(self, tmp_path: Path) -> None:
        tensors = {
            f"{PREFIX}.0.self_attn.q_proj.lora_A.weight": ("F16", [2, 3], b"\0" * 12),
            f"{PREFIX}.0.self_attn.q_proj.lora_B.weight": ("F16", [3, 2], b"\0" * 12),
        }
        write_adapter(tmp_path / "in", tensors, CONFIG)
        with pytest.raises(AdapterError, match="F16"):
            convert(tmp_path / "in", tmp_path / "out.gguf")
