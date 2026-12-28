# SPDX-License-Identifier: Apache-2.0
"""CPU-only contracts for action speed decisions and trajectory smoothness."""

from __future__ import annotations

import math
import unittest

from ora_ora.coordinator.adaptive_speed import (
    AdaptiveSpeedConfig,
    AdaptiveSpeedController,
    SpeedDecision,
    compute_trajectory_jerk_stats,
)


def _action(left: float = 0.0, right: float = 0.0, joint: float = 0.0) -> list[float]:
    return [joint] * 6 + [left] + [joint] * 6 + [right]


class TestSpeedConfig(unittest.TestCase):
    def test_invalid_settings(self):
        invalid = {
            "mode": ("unknown", None),
            "base_speed": (0.49, 2.51, math.nan, True),
            "min_speed": (0.49, 1.76, math.nan),
            "max_speed": (0.99, 2.51, math.inf),
            "entropy_low": (-0.01, 1.25, math.nan),
            "entropy_high": (0.35, math.inf),
            "p_think_brake_thresh": (-0.1, 1.1, math.nan),
            "gripper_delta_brake_thresh": (-0.01, math.inf),
            "post_inject_cooldown_chunks": (-1, 1.5, True),
            "ramp_up_max_delta": (0, -0.1, math.inf),
            "anti_stall_brake": (1, "false"),
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    AdaptiveSpeedConfig(**{field: value})

    def test_inclusive_speed_limits(self):
        for speed in (0.5, 2.5):
            cfg = AdaptiveSpeedConfig(min_speed=speed, max_speed=speed, base_speed=speed)
            controller = AdaptiveSpeedController(cfg)
            for entropy in (0.0, 0.8, 2.0):
                self.assertEqual(controller.step(entropy=entropy).speed, speed)
            self.assertEqual(controller.summary()["accelerated_fraction"], 0.0)


class TestAdaptiveSpeed(unittest.TestCase):
    def test_fixed_sweeps_ignore_ramp_and_brakes(self):
        for speed in (1.0, 1.5, 2.0):
            controller = AdaptiveSpeedController(AdaptiveSpeedConfig(mode="fixed", base_speed=speed))
            decision = controller.step(
                entropy=None, p_think=1.0, want_think=True, guard_fired=True,
                plan_just_injected=True, actions=[_action(), _action(right=0.5)],
            )
            self.assertEqual(decision, SpeedDecision(speed, speed, False, "fixed", 0.5))
            self.assertEqual(controller.step(entropy=2.0).speed, speed)
            self.assertEqual(controller.summary()["brake_counts"], {})

    def test_ramp_from_rest_immediate_deceleration_and_recovery(self):
        controller = AdaptiveSpeedController()
        for expected in (1.2, 1.4, 1.6, 1.75, 1.75):
            decision = controller.step(entropy=0.35)
            self.assertAlmostEqual(decision.speed, expected)
            self.assertEqual(decision.target_speed, 1.75)
            self.assertFalse(decision.braked)
        self.assertEqual(controller.step(entropy=0.8), SpeedDecision(1.375, 1.375, False, "entropy", 0.0))
        self.assertEqual(controller.step(entropy=1.25), SpeedDecision(1.0, 1.0, True, "high_entropy", 0.0))
        self.assertEqual(controller.step(entropy=0.0).speed, 1.2)

    def test_custom_entropy_ramp_and_saturation(self):
        cfg = AdaptiveSpeedConfig(
            min_speed=0.5, max_speed=2.5, entropy_low=1.0, entropy_high=3.0, ramp_up_max_delta=2.0,
        )
        controller = AdaptiveSpeedController(cfg)
        for entropy, speed in ((0, 2.5), (1, 2.5), (1.5, 2.0), (2.5, 1.0), (3, 0.5), (9, 0.5)):
            decision = controller.step(entropy=entropy)
            self.assertEqual((decision.speed, decision.target_speed), (speed, speed))

    def test_interpolation_roundoff_cannot_exceed_speed_ceiling(self):
        cfg = AdaptiveSpeedConfig(min_speed=0.85, max_speed=1.95, entropy_low=0.01, ramp_up_max_delta=2.0)
        decision = AdaptiveSpeedController(cfg).step(entropy=math.nextafter(cfg.entropy_low, math.inf))
        self.assertLessEqual(decision.speed, cfg.max_speed)
        self.assertLessEqual(decision.target_speed, cfg.max_speed)

    def test_brakes_from_full_speed(self):
        cases = (
            ({"want_think": True}, "want_think"),
            ({"p_think": 0.30}, "p_think"),
            ({"p_think": 1.0}, "p_think"),
            ({"guard_fired": True}, "anti_stall"),
            ({"plan_just_injected": True}, "post_inject_cooldown"),
            ({"actions": [_action(), _action(left=0.8)]}, "gripper_delta"),
            ({"actions": [_action(right=math.nan)]}, "invalid_gripper"),
            ({"p_think": math.nan}, "invalid_p_think"),
            ({"entropy": None}, "missing_entropy"),
            ({"entropy": math.inf}, "invalid_entropy"),
            ({"entropy": math.nan}, "invalid_entropy"),
        )
        for inputs, reason in cases:
            with self.subTest(reason=reason):
                controller = AdaptiveSpeedController()
                for _ in range(4):
                    controller.step(entropy=0, p_think=0.299)
                self.assertEqual(controller.summary()["speed_max"], 1.75)
                decision = controller.step(**{"entropy": 0, **inputs})
                self.assertTrue(decision.braked)
                self.assertEqual((decision.speed, decision.target_speed), (1.0, 1.0))
                self.assertEqual(decision.reason, reason)
                self.assertEqual(controller.summary()["brake_counts"], {reason: 1})

    def test_cooldown_restarts_and_overlapping_brakes_consume_one_chunk(self):
        controller = AdaptiveSpeedController()
        controller.step(entropy=0)
        first = controller.step(entropy=0, plan_just_injected=True)
        self.assertEqual(first.reason, "post_inject_cooldown")
        self.assertEqual(first.speed, 1.0)
        overlap = controller.step(entropy=0, plan_just_injected=True, guard_fired=True, want_think=True)
        self.assertEqual(overlap.reason, "anti_stall")
        self.assertEqual(controller.step(entropy=0).reason, "post_inject_cooldown")
        self.assertEqual(controller.step(entropy=0).speed, 1.2)
        self.assertEqual(controller.summary()["brake_counts"], {"anti_stall": 1, "post_inject_cooldown": 2})

    def test_guard_and_cooldown_can_be_disabled(self):
        cfg = AdaptiveSpeedConfig(anti_stall_brake=False, post_inject_cooldown_chunks=0)
        controller = AdaptiveSpeedController(cfg)
        decision = controller.step(entropy=0, guard_fired=True, plan_just_injected=True)
        self.assertFalse(decision.braked)
        self.assertEqual(decision.speed, 1.2)

    def test_gripper_excursions_include_slow_motion_and_reversals(self):
        for channel in ("left", "right"):
            with self.subTest(channel=channel):
                controller = AdaptiveSpeedController()
                chunk = [_action(**{channel: x}) for x in (0.0, 0.03, 0.06, 0.03, 0.0)]
                decision = controller.step(entropy=0, actions=chunk)
                self.assertEqual(decision, SpeedDecision(1.0, 1.0, True, "gripper_delta", 0.06))
                self.assertFalse(controller.step(entropy=0, actions=[_action()]).braked)

    def test_grippers_are_independent_and_threshold_is_strict(self):
        controller = AdaptiveSpeedController()
        chunk = [_action(right=1.0), _action(left=0.05, right=1.0, joint=3.0)]
        decision = controller.step(entropy=0, actions=chunk)
        self.assertEqual(decision.max_gripper_delta, 0.05)
        self.assertFalse(decision.braked)
        chunk[-1][6] = 0.25
        decision = controller.step(entropy=0, actions=[_action(left=0.25, right=1.0)])
        self.assertAlmostEqual(decision.max_gripper_delta, 0.20)
        self.assertEqual(decision.reason, "gripper_delta")

    def test_custom_thresholds_have_no_gripper_dead_band(self):
        cfg = AdaptiveSpeedConfig(p_think_brake_thresh=0.6, gripper_delta_brake_thresh=0.1)
        controller = AdaptiveSpeedController(cfg)
        decision = controller.step(entropy=0, p_think=0.59, actions=[_action(0.1), _action()])
        self.assertFalse(decision.braked)
        over = math.nextafter(cfg.gripper_delta_brake_thresh, math.inf)
        self.assertEqual(controller.step(entropy=0, actions=[_action(over)]).reason, "gripper_delta")
        self.assertEqual(controller.step(entropy=0, p_think=0.6).reason, "p_think")

    def test_boundary_motion_survives_missing_actions_and_another_brake(self):
        controller = AdaptiveSpeedController()
        controller.step(entropy=0, actions=[_action(right=1.0)], guard_fired=True)
        for actions in (None, [], [[0.0] * 7]):
            self.assertEqual(controller.step(entropy=0, actions=actions).max_gripper_delta, 0.0)
        decision = controller.step(entropy=0, actions=[_action(right=0.97), _action(right=0.94)])
        self.assertEqual(decision.reason, "gripper_delta")
        self.assertAlmostEqual(decision.max_gripper_delta, 0.06)

    def test_custom_gripper_channels_track_by_index(self):
        controller = AdaptiveSpeedController()
        controller.step(entropy=0, actions=[[0, 1]], gripper_indices=(0, 1))
        self.assertFalse(controller.step(entropy=0, actions=[[0, 1]], gripper_indices=(1, 0)).braked)
        self.assertTrue(controller.step(entropy=0, actions=[[0.2, 1]], gripper_indices=(0,)).braked)
        self.assertFalse(controller.step(entropy=0, actions=[[1, 0]], gripper_indices=()).braked)
        with self.assertRaisesRegex(ValueError, "gripper_indices"):
            controller.step(entropy=0, actions=[[0, 0]], gripper_indices=(-1,))

    def test_episode_summary_and_reset(self):
        controller = AdaptiveSpeedController()
        empty = controller.summary()
        self.assertEqual(empty["chunks"], 0)
        self.assertIsNone(empty["speed_mean"])
        controller.step(entropy=0)
        controller.step(entropy=0)
        controller.step(entropy=0, want_think=True)
        controller.step(entropy=0, plan_just_injected=True, actions=[_action(left=1)])
        summary = controller.summary()
        self.assertEqual(summary["chunks"], 4)
        self.assertAlmostEqual(summary["speed_mean"], 1.15)
        self.assertAlmostEqual(summary["speed_p50"], 1.1)
        self.assertEqual((summary["speed_min"], summary["speed_max"]), (1.0, 1.4))
        self.assertEqual(summary["brake_counts"], {"want_think": 1, "post_inject_cooldown": 1})
        self.assertEqual(summary["accelerated_fraction"], 0.5)
        summary["brake_counts"].clear()
        self.assertEqual(controller.summary()["brake_counts"]["want_think"], 1)
        controller.reset()
        self.assertEqual(controller.summary(), empty)
        self.assertEqual(controller.step(entropy=0, actions=[_action()]).speed, 1.2)
        controller.reset()
        self.assertEqual(controller.step(entropy=0).speed, 1.2)

    def test_accelerated_fraction_excludes_roundoff(self):
        cfg = AdaptiveSpeedConfig(ramp_up_max_delta=1e-6)
        controller = AdaptiveSpeedController(cfg)
        controller.step(entropy=0)
        controller.step(entropy=0)
        self.assertEqual(controller.summary()["accelerated_fraction"], 0.5)


class TestTrajectoryJerk(unittest.TestCase):
    def test_uniform_motion_and_quadratic(self):
        linear = [[i, 2 * i] for i in range(6)]
        stats = compute_trajectory_jerk_stats(linear, 0.25)
        self.assertEqual(set(stats.values()), {0.0})
        quadratic = [i * i for i in range(6)]
        stats = compute_trajectory_jerk_stats(quadratic, 0.5)
        for metric in ("rms", "p95", "max"):
            self.assertAlmostEqual(stats[f"accel_{metric}"], 8.0)
            self.assertEqual(stats[f"jerk_{metric}"], 0.0)

    def test_joint_norms_time_scaling_and_interpolated_p95(self):
        # At dt=0.5 these samples give acceleration norms [40, 60, 100] and jerk norms [40, 80].
        positions = [(3 * x, -4 * x) for x in (0, 1, 4, 10, 21)]
        stats = compute_trajectory_jerk_stats(positions, 0.5)
        self.assertAlmostEqual(stats["accel_rms"], math.sqrt(15200 / 3))
        self.assertAlmostEqual(stats["jerk_rms"], math.sqrt(4000))
        self.assertEqual((stats["accel_p95"], stats["accel_max"]), (96, 100))
        self.assertEqual((stats["jerk_p95"], stats["jerk_max"]), (78, 80))

    def test_short_trajectories_report_only_observable_derivatives(self):
        for samples in ([], [[1]], [[1], [2]]):
            self.assertEqual(set(compute_trajectory_jerk_stats(samples, 1).values()), {None})
        stats = compute_trajectory_jerk_stats([[0], [1], [4]], 1)
        self.assertEqual(stats["accel_p95"], 2)
        self.assertIsNone(stats["jerk_rms"])
        self.assertEqual(compute_trajectory_jerk_stats([[0], [1], [8], [27]], 1)["jerk_p95"], 6)

    def test_invalid_time_and_positions(self):
        for dt in (0, -1, math.nan, math.inf, True):
            with self.subTest(dt=dt), self.assertRaisesRegex(ValueError, "dt"):
                compute_trajectory_jerk_stats([], dt)
        for positions in ([[]], [[1], [1, 2]], [[math.inf]], [[math.nan]]):
            with self.subTest(positions=positions), self.assertRaises(ValueError):
                compute_trajectory_jerk_stats(positions, 1)
        with self.assertRaisesRegex(ValueError, "overflow"):
            compute_trajectory_jerk_stats([0, 1e308, 1e308, 0], 1e-300)


if __name__ == "__main__":
    unittest.main()
