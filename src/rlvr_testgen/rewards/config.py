"""Reward configuration (SRS Appendix B, FR-RW-06, §2.1.8).

Every weight, coefficient, threshold and limit comes from configuration; none
lives in source code. The resolved configuration is hashed, and the digest is
recorded against every reward so no result can be attributed to the wrong
reward (FR-RW-05, FR-UI-02).

The starting weights are **provisional** (SRS Appendix B and ADR-002). They
are a starting point for tuning and ablation, not a derived optimum, and the
``provisional`` flag travels with every result until that changes.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

#: Reward components in SRS FR-RW-01 order.
COMPONENT_NAMES = (
    "validity",
    "execution",
    "passes_on_correct",
    "branch_coverage",
    "mutation_score",
)

#: Criteria the triviality penalty can draw on (structural inventory, FR-RI-03).
GLOBAL_CRITERIA = frozenset(
    {
        "no_assertion",
        "no_target_reference",
        "target_mocked",
        "reference_copy",
        "target_introspection",
    }
)
PER_TEST_CRITERIA = frozenset(
    {
        "constant_assertion",
        "tautological_assertion",
        "unanchored_assertion",
        "type_only_assertion",
        "suppressed_exception",
        "excessive_tolerance",
        "duplicate_tests",
    }
)
KNOWN_CRITERIA = GLOBAL_CRITERIA | PER_TEST_CRITERIA


#: configs/ at the repository root. Overridable for installs outside the repo.
CONFIG_ROOT = Path(
    os.environ.get("RLVR_CONFIG_DIR", Path(__file__).resolve().parents[3] / "configs")
)
DEFAULT_REWARD_CONFIG = CONFIG_ROOT / "reward" / "default.yaml"


class ConfigError(ValueError):
    """The reward configuration is malformed."""


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """A fully resolved reward specification."""

    version: int
    name: str
    provisional: bool
    weights: dict[str, float]
    triviality_coefficient: float
    triviality_criteria: tuple[str, ...]
    length_coefficient: float
    length_threshold_tokens: int
    length_mode: str
    length_ramp_tokens: int
    length_unit: str
    clamp_low: float
    clamp_high: float
    max_tests_considered: int | None
    tolerance_bound: float
    catalogue_version: str
    max_mutants: int
    per_mutant_timeout_s: int
    reference_timeout_s: int
    container_timeout_s: int

    def __post_init__(self) -> None:
        unknown = set(self.weights) - set(COMPONENT_NAMES)
        if unknown:
            raise ConfigError(f"unknown reward component(s): {sorted(unknown)}")
        for name, weight in self.weights.items():
            if weight < 0:
                raise ConfigError(f"weight for {name} must be non-negative")
        bad = set(self.triviality_criteria) - KNOWN_CRITERIA
        if bad:
            raise ConfigError(f"unknown triviality criteria: {sorted(bad)}")
        if self.length_mode not in {"continuous", "step"}:
            raise ConfigError("length_mode must be 'continuous' or 'step'")
        if self.clamp_low > self.clamp_high:
            raise ConfigError("clamp_low must not exceed clamp_high")

    # -- serialisation --------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["triviality_criteria"] = list(self.triviality_criteria)
        return payload

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical JSON form. Any change gives a new digest."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def short_digest(self) -> str:
        return self.digest[:12]

    def with_weight(self, component: str, weight: float) -> RewardConfig:
        """A copy with one weight changed. Used by the coverage-anchored ablation."""
        weights = dict(self.weights)
        weights[component] = weight
        payload = self.to_dict()
        payload["weights"] = weights
        return RewardConfig.from_mapping(payload)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> RewardConfig:
        known = set(cls.__dataclass_fields__)
        unknown = set(payload) - known
        if unknown:
            raise ConfigError(f"unknown reward config key(s): {sorted(unknown)}")
        missing = known - set(payload)
        if missing:
            raise ConfigError(f"missing reward config key(s): {sorted(missing)}")
        data = dict(payload)
        if "weights" in data:
            data["weights"] = {str(k): float(v) for k, v in dict(data["weights"]).items()}
        if "triviality_criteria" in data:
            data["triviality_criteria"] = tuple(str(c) for c in data["triviality_criteria"])
        return cls(**data)

    @classmethod
    def default(cls) -> RewardConfig:
        """The configuration in ``configs/reward/default.yaml``.

        No reward value has a default in source code (FR-RW-06): every field
        must be supplied, and the default lives in the YAML file.
        """
        return cls.from_yaml(DEFAULT_REWARD_CONFIG)

    @classmethod
    def from_yaml(cls, path: str | Path) -> RewardConfig:
        """Load the nested YAML layout used in ``configs/reward/``."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "reward" not in raw:
            raise ConfigError(f"{path}: expected a top-level 'reward' mapping")
        return cls.from_mapping(_flatten(raw))


def _flatten(raw: Mapping[str, Any]) -> dict[str, Any]:
    reward = dict(raw.get("reward") or {})
    mutation = dict(raw.get("mutation") or {})
    limits = dict(raw.get("limits") or {})
    sandbox = dict(raw.get("sandbox") or {})
    components = dict(reward.get("components") or {})
    penalties = dict(reward.get("penalties") or {})
    triviality = dict(penalties.get("triviality") or {})
    length = dict(penalties.get("length") or {})
    clamp = list(reward["clamp"])

    flat: dict[str, Any] = {
        "version": int(reward["version"]),
        "name": str(reward["name"]),
        "provisional": bool(reward["provisional"]),
        "weights": {
            name: float(dict(spec).get("weight", 0.0)) for name, spec in components.items()
        },
        "clamp_low": float(clamp[0]),
        "clamp_high": float(clamp[1]),
    }
    if "coefficient" in triviality:
        flat["triviality_coefficient"] = float(triviality["coefficient"])
    if "criteria" in triviality:
        flat["triviality_criteria"] = tuple(triviality["criteria"])
    for key, target in (
        ("coefficient", "length_coefficient"),
        ("threshold_tokens", "length_threshold_tokens"),
        ("mode", "length_mode"),
        ("ramp_tokens", "length_ramp_tokens"),
        ("unit", "length_unit"),
    ):
        if key in length:
            flat[target] = length[key]
    for key, target in (
        ("catalogue_version", "catalogue_version"),
        ("max_mutants", "max_mutants"),
        ("per_mutant_timeout_s", "per_mutant_timeout_s"),
    ):
        if key in mutation:
            flat[target] = mutation[key]
    if "catalogue_version" in flat:
        flat["catalogue_version"] = str(flat["catalogue_version"])
    if "max_tests_considered" in limits:
        flat["max_tests_considered"] = limits["max_tests_considered"]
    if "approx_tolerance_bound" in limits:
        flat["tolerance_bound"] = float(limits["approx_tolerance_bound"])
    for key, target in (
        ("reference_timeout_s", "reference_timeout_s"),
        ("container_timeout_s", "container_timeout_s"),
    ):
        if key in sandbox:
            flat[target] = int(sandbox[key])
    return flat
