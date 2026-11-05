"""Convert the trained adapters to the format llama-server loads (ADR-009).

    uv run python scripts/convert_adapters_to_gguf.py

Reads the sources listed in configs/serving/demo.yaml. Writes next to the base model,
outside the repository. An adapter whose source is missing is reported and skipped, and
the web page then does not offer the policies that need it.
"""

from __future__ import annotations

from rlvr_testgen.serving.lora_gguf import AdapterError, convert
from rlvr_testgen.serving.pipeline import DemoSettings


def main() -> int:
    settings = DemoSettings.load()
    missing = 0
    for name, source in settings.adapter_sources.items():
        if not (source / "adapter_model.safetensors").is_file():
            print(f"{name}: no adapter at {source}")
            missing += 1
            continue
        output = settings.adapter_dir / f"{name}.gguf"
        try:
            count = convert(source, output)
        except AdapterError as exc:
            print(f"{name}: not converted: {exc}")
            missing += 1
            continue
        print(f"{name}: {count} tensors, {output.stat().st_size / 1e6:.1f} MB, {output}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
