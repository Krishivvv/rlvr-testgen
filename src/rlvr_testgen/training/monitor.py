"""Training health monitoring (SRS M14, FR-MT-01 to FR-MT-06).

Evaluates health predicates over the per-step metric stream of a GRPO run:

``exploration_collapse`` - mean within-group reward standard deviation below a
    floor for N consecutive steps. Group-relative advantage is then zero and
    the run has stopped learning. Action: **halt** (SRS Figure 9).
``kl_explosion`` - KL divergence from the reference policy above a ceiling.
    Action: **halt**.
``flat_reward`` - mean reward has not moved by more than a tolerance over a
    window. Action: **alert**.
``reward_hacking`` - total reward is rising over a window while the
    mutation-score component is not (FR-MT-03). This is the only training-time
    signature of reward hacking: the total-reward curve of a policy exploiting
    the coverage term looks exactly like one that is improving. Action:
    **flag and keep running** - the run is producing RQ3 evidence - and retain
    the completions of the window.

Thresholds come from configuration (``configs/training/monitor.yaml``).
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

HALT = "halt"
ALERT = "alert"
FLAG = "flag"


@dataclass(frozen=True, slots=True)
class MonitorConfig:
    window: int
    collapse_std_floor: float
    collapse_steps: int
    kl_ceiling: float
    flat_tolerance: float
    hacking_min_reward_slope: float
    hacking_max_mutation_slope: float

    @classmethod
    def from_yaml(cls, path: str | Path) -> MonitorConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["monitor"]
        return cls(**{key: raw[key] for key in cls.__dataclass_fields__})


@dataclass(frozen=True, slots=True)
class StepMetrics:
    step: int
    reward_mean: float
    group_std_mean: float
    mutation_mean: float
    kl: float | None = None

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> StepMetrics:
        return cls(
            step=int(row["step"]),
            reward_mean=float(row["reward_mean"]),
            group_std_mean=float(row["group_std_mean"]),
            mutation_mean=float(row["mutation_mean"]),
            kl=None if row.get("kl") is None else float(row["kl"]),
        )


@dataclass(frozen=True, slots=True)
class Alert:
    kind: str
    action: str
    step: int
    detail: str


def _slope(values: Sequence[float]) -> float:
    """Least-squares slope per step."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = range(n)
    x_mean = (n - 1) / 2
    y_mean = statistics.fmean(values)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values, strict=True))
    denominator = sum((x - x_mean) ** 2 for x in xs)
    return numerator / denominator


def evaluate(history: Sequence[StepMetrics], config: MonitorConfig) -> list[Alert]:
    """Alerts raised by the latest step, given the history up to and including it."""
    if not history:
        return []
    alerts: list[Alert] = []
    current = history[-1]

    recent = history[-config.collapse_steps :]
    if len(recent) == config.collapse_steps and all(
        m.group_std_mean < config.collapse_std_floor for m in recent
    ):
        alerts.append(
            Alert(
                "exploration_collapse",
                HALT,
                current.step,
                f"within-group reward std < {config.collapse_std_floor} for "
                f"{config.collapse_steps} steps: zero advantage, no learning signal",
            )
        )

    if current.kl is not None and current.kl > config.kl_ceiling:
        alerts.append(
            Alert("kl_explosion", HALT, current.step, f"KL {current.kl:.3f} > {config.kl_ceiling}")
        )

    window = history[-config.window :]
    if len(window) == config.window:
        rewards = [m.reward_mean for m in window]
        mutation = [m.mutation_mean for m in window]
        if max(rewards) - min(rewards) <= config.flat_tolerance:
            alerts.append(
                Alert(
                    "flat_reward", ALERT, current.step, f"reward range <= {config.flat_tolerance}"
                )
            )
        reward_slope = _slope(rewards)
        mutation_slope = _slope(mutation)
        if (
            reward_slope >= config.hacking_min_reward_slope
            and mutation_slope <= config.hacking_max_mutation_slope
        ):
            alerts.append(
                Alert(
                    "reward_hacking",
                    FLAG,
                    current.step,
                    f"reward slope {reward_slope:+.4f}/step while mutation slope "
                    f"{mutation_slope:+.4f}/step: retain this window's completions (FR-MT-03)",
                )
            )
    return alerts
