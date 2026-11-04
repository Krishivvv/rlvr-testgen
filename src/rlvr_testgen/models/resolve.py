"""Where a model's weights come from, recorded rather than assumed.

Hosted kernels without internet (an unverified Kaggle account) cannot download
from the Hugging Face Hub, so the weights travel as a private dataset. A model
is always NAMED by its Hub id in configs (that is what identifies it); the
environment variable ``RLVR_MODEL_OVERRIDES`` maps ids to local directories
on the host that has them:

    RLVR_MODEL_OVERRIDES="Qwen/Qwen2.5-Coder-0.5B-Instruct=/kaggle/input/.../qwen"

Separate several mappings with ``;``. Callers record :func:`describe_source`
next to their results, so a run says which files it actually loaded.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ENV = "RLVR_MODEL_OVERRIDES"


def overrides(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    raw = (environ if environ is not None else os.environ).get(ENV, "")
    mapping: dict[str, str] = {}
    for part in raw.split(";"):
        if "=" in part:
            model_id, _, path = part.partition("=")
            if model_id.strip() and path.strip():
                mapping[model_id.strip()] = path.strip()
    return mapping


def resolve_model(model_id: str, environ: Mapping[str, str] | None = None) -> str:
    """The local directory for ``model_id`` if one is mapped, else the id itself."""
    return overrides(environ).get(model_id, model_id)


def _weights_digest(directory: Path) -> str | None:
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        return None
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def describe_source(model_id: str, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Model id, where it was loaded from, and a digest of local weights."""
    path = resolve_model(model_id, environ)
    local = Path(path)
    return {
        "model_id": model_id,
        "loaded_from": path,
        "weights_sha256": _weights_digest(local) if local.is_dir() else None,
    }


def native_bf16() -> bool:  # pragma: no cover - needs torch
    """True only with NATIVE bfloat16 (compute capability 8.0 or higher).

    ``torch.cuda.is_bf16_supported()`` defaults to counting software emulation,
    so it says True on a T4 (capability 7.5), where matrix multiplication in
    bfloat16 then raises at the first forward pass. Use float16 there.
    """
    import torch

    return bool(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    )
