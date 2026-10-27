"""Merge the shards of one sharded evaluation into a single run directory.

    uv run python scripts/merge_shards.py OUT_DIR SHARD_DIR [SHARD_DIR ...]

Refuses unless every shard ran the same evaluation configuration, reward
configuration, prompt and model (eval/reward/prompt digests and the model's
SHA-256), and unless the shards are distinct parts (k/n) of one split-up whose
tasks do not overlap. The merged manifest lists every shard's manifest, so the
sandbox each shard scored under stays on record. Records are copied, never
rewritten in place: the shard directories are left untouched and the merged
copy carries the merged run id. The summary is recomputed by ``summarise``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rlvr_testgen.eval.harness import EvalConfig, _load_records, summarise

IDENTITY = ("eval_config_digest", "reward_config_digest", "prompt_digest")


def merge(out: Path, shards: list[Path]) -> dict[str, Any]:
    manifests = [json.loads((s / "manifest.json").read_text(encoding="utf-8")) for s in shards]
    first = manifests[0]
    for key in IDENTITY:
        values = {m[key] for m in manifests}
        if len(values) != 1:
            msg = f"shards disagree on {key}: {sorted(values)}"
            raise ValueError(msg)
    models = {(m.get("generator") or {}).get("model_sha256") for m in manifests}
    if len(models) != 1:
        msg = f"shards used different model files: {sorted(map(str, models))}"
        raise ValueError(msg)
    parts = [tuple(m.get("shard") or ()) for m in manifests]
    counts = {p[1] for p in parts if len(p) == 2}
    if len(counts) != 1 or len(set(parts)) != len(parts):
        msg = f"not distinct parts of one split-up: {parts}"
        raise ValueError(msg)

    records: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], Path] = {}
    for shard in shards:
        for record in _load_records(shard / "records.jsonl"):
            key = (record["split"], record["task_id"])
            if seen.setdefault(key, shard) != shard:
                msg = f"task {key} appears in two shards"
                raise ValueError(msg)
            records.append(record)

    count = counts.pop()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        **{k: v for k, v in first.items() if k not in {"shard", "scoring_sessions", "sandbox"}},
        "run_id": out.name,
        "merged_from": [
            {"directory": s.name, "shard": m.get("shard"), "manifest": m}
            for s, m in zip(shards, manifests, strict=True)
        ],
        "shards_present": len(shards),
        "shards_expected": count,
        "complete": len(shards) == count,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (out / "records.jsonl").open("w", encoding="utf-8") as sink:
        for record in records:
            sink.write(json.dumps({**record, "run_id": out.name}) + "\n")
    config = EvalConfig.from_dict(first["eval_config"])
    summary = summarise(records, config, manifest)
    summary["shards_present"], summary["shards_expected"] = len(shards), count
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args(argv)
    summary = merge(args.out, args.shards)
    print(json.dumps({k: v for k, v in summary.items() if k != "generator"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
