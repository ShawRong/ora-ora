# SPDX-License-Identifier: Apache-2.0
"""Per-chunk execution speed control and joint trajectory evaluation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from numbers import Real
from statistics import fmean, median, quantiles
from typing import Literal, Sequence


@dataclass(frozen=True)
class AdaptiveSpeedConfig:
    mode: Literal["fixed", "adaptive"] = "adaptive"
    base_speed: float = 1.0
    min_speed: float = 1.0
    max_speed: float = 1.75
    entropy_low: float = 0.35
    entropy_high: float = 1.25
    p_think_brake_thresh: float = 0.30
    gripper_delta_brake_thresh: float = 0.05
    post_inject_cooldown_chunks: int = 2
    ramp_up_max_delta: float = 0.20
    anti_stall_brake: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("fixed", "adaptive"):
            raise ValueError("mode must be 'fixed' or 'adaptive'")
        for name in (
            "base_speed", "min_speed", "max_speed", "entropy_low", "entropy_high",
            "p_think_brake_thresh", "gripper_delta_brake_thresh", "ramp_up_max_delta",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        # Fixed sweeps may exceed the adaptive ceiling.
        if not 0.5 <= self.base_speed <= 2.5:
            raise ValueError("base_speed must be in [0.5, 2.5]")
        if not 0.5 <= self.min_speed <= self.max_speed <= 2.5:
            raise ValueError("expected 0.5 <= min_speed <= max_speed <= 2.5")
        if not 0 <= self.entropy_low < self.entropy_high:
            raise ValueError("expected 0 <= entropy_low < entropy_high")
        if not 0 <= self.p_think_brake_thresh <= 1:
            raise ValueError("p_think_brake_thresh must be in [0, 1]")
        if self.gripper_delta_brake_thresh < 0:
            raise ValueError("gripper_delta_brake_thresh must be non-negative")
        if self.ramp_up_max_delta <= 0:
            raise ValueError("ramp_up_max_delta must be positive")
        if type(self.post_inject_cooldown_chunks) is not int or self.post_inject_cooldown_chunks < 0:
            raise ValueError("post_inject_cooldown_chunks must be a non-negative integer")
        if type(self.anti_stall_brake) is not bool:
            raise ValueError("anti_stall_brake must be a boolean")


@dataclass(frozen=True)
class SpeedDecision:
    speed: float
    target_speed: float  # After brakes, before the acceleration limit.
    braked: bool
    reason: str
    max_gripper_delta: float


class AdaptiveSpeedController:
    def __init__(self, config: AdaptiveSpeedConfig | None = None) -> None:
        self.config = config or AdaptiveSpeedConfig()
        self.reset()

    def reset(self) -> None:
        self._speed = self.config.min_speed
        self._cooldown = 0
        self._last_grippers: dict[int, float] = {}
        self._speeds: list[float] = []
        self._brake_counts: Counter[str] = Counter()

    # Include the last observed command in each channel's peak-to-peak excursion.
    # Track endpoints even when a different signal is already forcing a brake.
    def _gripper_motion(
        self, actions: Sequence[Sequence[float]] | None, indices: tuple[int, ...]
    ) -> tuple[float, bool]:
        if actions is None:
            return 0.0, True
        delta = 0.0
        valid = True
        latest = {}
        for i in indices:
            if type(i) is not int or i < 0:
                raise ValueError("gripper_indices must contain non-negative integers")
            low = high = self._last_grippers.get(i)
            for row in actions:
                if i >= len(row):
                    continue
                value = float(row[i])
                if not math.isfinite(value):
                    valid = False
                    continue
                latest[i] = value
                low = value if low is None else min(low, value)
                high = value if high is None else max(high, value)
            if low is not None and high is not None:
                delta = max(delta, high - low)
        self._last_grippers.update(latest)
        return delta, valid

    # The injection chunk counts as the first cooldown chunk. Overlapping brake
    # signals consume one chunk and record a single reason, prioritizing motion.
    def step(
        self,
        *,
        entropy: float | None,
        p_think: float = 0.0,
        want_think: bool = False,
        actions: Sequence[Sequence[float]] | None = None,
        gripper_indices: tuple[int, ...] = (6, 13),
        plan_just_injected: bool = False,
        guard_fired: bool = False,
    ) -> SpeedDecision:
        cfg = self.config
        delta, valid_grippers = self._gripper_motion(actions, gripper_indices)
        if plan_just_injected:
            self._cooldown = cfg.post_inject_cooldown_chunks

        target = cfg.min_speed
        brake = None
        if cfg.mode == "fixed":
            target = cfg.base_speed
        elif guard_fired and cfg.anti_stall_brake:
            brake = "anti_stall"
        elif not valid_grippers:
            brake = "invalid_gripper"
        elif delta > cfg.gripper_delta_brake_thresh:
            brake = "gripper_delta"
        elif want_think:
            brake = "want_think"
        elif not 0.0 <= p_think <= 1.0:
            brake = "invalid_p_think"
        elif p_think >= cfg.p_think_brake_thresh:
            brake = "p_think"
        elif self._cooldown:
            brake = "post_inject_cooldown"
        elif entropy is None:
            brake = "missing_entropy"
        elif not math.isfinite(entropy) or entropy < 0:
            brake = "invalid_entropy"
        elif entropy >= cfg.entropy_high:
            brake = "high_entropy"
        elif entropy <= cfg.entropy_low:
            target = cfg.max_speed
        else:
            fraction = (cfg.entropy_high - float(entropy)) / (cfg.entropy_high - cfg.entropy_low)
            target = min(cfg.max_speed, cfg.min_speed + fraction * (cfg.max_speed - cfg.min_speed))

        self._cooldown = max(0, self._cooldown - 1)
        self._speed = target if cfg.mode == "fixed" else min(target, self._speed + cfg.ramp_up_max_delta)
        self._speeds.append(self._speed)
        if brake is not None:
            self._brake_counts[brake] += 1
        reason = brake or ("fixed" if cfg.mode == "fixed" else "entropy")
        return SpeedDecision(self._speed, target, brake is not None, reason, delta)

    def summary(self) -> dict:
        speeds = self._speeds
        accelerated = sum(speed > self.config.min_speed + 1e-6 for speed in speeds)
        return {
            "chunks": len(speeds),
            "speed_mean": fmean(speeds) if speeds else None,
            "speed_p50": median(speeds) if speeds else None,
            "speed_min": min(speeds, default=None),
            "speed_max": max(speeds, default=None),
            "brake_counts": dict(self._brake_counts),
            "accelerated_fraction": accelerated / len(speeds) if speeds else 0.0,
        }


def _rate(current: tuple[float, ...], previous: tuple[float, ...], dt: float) -> tuple[float, ...]:
    return tuple((a - b) / dt for a, b in zip(current, previous, strict=True))


# Take uniform finite differences of joint vectors or a single joint's samples.
# Summarize the L2 norm at each step, returning None for unavailable derivatives.
def compute_trajectory_jerk_stats(
    joint_positions: Sequence[Sequence[float]] | Sequence[float], dt: float
) -> dict[str, float | None]:
    if isinstance(dt, bool) or not isinstance(dt, Real) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    accelerations = []
    jerks = []
    prev_position = prev_velocity = prev_accel = None
    for row in joint_positions:
        position = (float(row),) if isinstance(row, Real) else tuple(map(float, row))
        if not position or not all(map(math.isfinite, position)):
            raise ValueError("joint_positions must contain non-empty rows of finite values")
        if prev_position is not None:
            if len(position) != len(prev_position):
                raise ValueError("joint_positions must have a consistent number of joints")
            velocity = _rate(position, prev_position, dt)
            if prev_velocity is not None:
                accel = _rate(velocity, prev_velocity, dt)
                accelerations.append(math.hypot(*accel))
                if prev_accel is not None:
                    jerks.append(math.hypot(*_rate(accel, prev_accel, dt)))
                prev_accel = accel
            prev_velocity = velocity
        prev_position = position

    stats: dict[str, float | None] = {}
    for name, values in (("accel", accelerations), ("jerk", jerks)):
        rms = math.hypot(*values) / math.sqrt(len(values)) if values else None
        peak = max(values, default=None)
        p95 = quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else peak
        stats.update({f"{name}_rms": rms, f"{name}_p95": p95, f"{name}_max": peak})
    if any(value is not None and not math.isfinite(value) for value in stats.values()):
        raise ValueError("trajectory statistics overflowed for the given joint_positions and dt")
    return stats
