"""CPU integration checks for deployment plans and profile isolation."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from ora_ora import cli
from ora_ora.config import load_deployment_config, load_raw_yaml
from ora_ora.coordinator import MultiActorHub
from ora_ora.serving import mtp_action_drafter as mtp
from ora_ora.serving.single_gpu_dual_role import DualRoleConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SHARED = CONFIGS / "single_gpu_shared_1plus1_nvfp4.yaml"
FLEET = CONFIGS / "fleet_1plus2_nvfp4.yaml"


class TestDeploymentPlans(unittest.TestCase):
    def plan(self, path, profile="ordinary", *options):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err), patch.object(cli.subprocess, "Popen") as launch:
            rc = cli.main(["serve", "--profile", profile, "--config", str(path), "--dry-run", *options])
            launch.assert_not_called()
        if rc:
            self.assertEqual(rc, 2)
            raise ValueError(err.getvalue())
        return json.loads(out.getvalue())

    def test_shared_runtime_parity(self):
        plan = self.plan(SHARED, "oh-my-gah")
        worker = DualRoleConfig.from_yaml(SHARED)
        self.assertTrue(worker.actor_config().temporal_repeat)
        self.assertEqual(DualRoleConfig(**plan["shared_worker"]), worker)
        self.assertEqual(plan["gpu_topology"]["required_gpus"], 1)
        self.assertEqual(plan["gdn_bridge"]["transport"], "d2d")
        self.assertEqual(plan["env"]["ORA_ACTION_HEAD_ALL_STEPS"], "0")
        self.assertNotIn("thinker", plan)
        override = self.plan(SHARED, "oh-my-gah", "--model-dir", "weights")
        self.assertEqual(override["shared_worker"]["checkpoint"], "weights/policy-nvfp4")

    def test_no_implicit_preview_or_two_process_fallback(self):
        with self.assertRaisesRegex(ValueError, "oh-my-gah"):
            self.plan(SHARED)
        strict_plan = self.plan(SHARED, "oh-my-gah", "--no-fast-w8a8-prefill")
        self.assertFalse(strict_plan["shared_worker"]["fast_w8a8_prefill"])
        self.assertEqual(strict_plan["env"]["ORA_MIXED_PREFILL_W8A8"], "0")
        with self.assertRaisesRegex(ValueError, "no separate server overrides"):
            self.plan(SHARED, "oh-my-gah", "--no-temporal-repeat")
        with redirect_stderr(StringIO()), patch.object(cli.subprocess, "Popen") as launch:
            self.assertEqual(cli.main(["serve", "--profile", "oh-my-gah", "--config", str(SHARED)]), 2)
            launch.assert_not_called()

    def test_fleet_sessions(self):
        for profile in ("ordinary", "oh-my-gah"):
            plan = self.plan(FLEET, profile)
            self.assertEqual(plan["coordinator"]["class"], "ora_ora.coordinator.MultiActorHub")
            hub = MultiActorHub(2, think=AsyncMock(), shm_root=Path(plan["gdn_bridge"]["shm_root"]))
            self.assertEqual(plan["fleet"]["robots"], list(hub.robot_ids))
            self.assertEqual(plan["coordinator"]["w_wait_ms"], 0)
            self.assertEqual(plan["gdn_bridge"]["shm_root"], "/dev/shm/ora_ora_gdn")
            self.assertEqual(plan["thinker"]["max_text_tokens"], 96)
            self.assertEqual([plan[role]["gpu_id"] for role in ("actor", "thinker")], [1, 6])
            self.assertEqual(plan["actor"]["env"]["ORA_MIXED_PREFILL_W8A8"], "0")
            self.assertTrue(plan["actor"]["mtp_enabled"])
            self.assertEqual(plan["actor"]["env"]["ORA_MTP_DRAFTER_CKPT"], "temporal_repeat")
            self.assertNotIn("DFLASH_ACTION_SKIP", plan["thinker"]["env"])

    def test_fleet_drafts_are_private_to_each_robot(self):
        first, second = self.plan(FLEET)["fleet"]["robots"]
        self.addCleanup(mtp.reset_session)
        mtp._record_prev_fsq(first, [1] * 5)
        mtp._record_prev_fsq(second, [2] * 5)
        self.assertEqual(mtp.repeat_slots(first), [mtp.FSQ_BASE + 1] * 5)
        mtp.reset_session(first)
        self.assertEqual(mtp.repeat_slots(first), [-1] * 5)
        self.assertEqual(mtp.repeat_slots(second), [mtp.FSQ_BASE + 2] * 5)

    def test_invalid_topologies(self):
        for path, section, key, value in (
            (SHARED, "shared_worker", "tokens_per_yield", 9),
            (SHARED, "shared_worker", "unknown", True),
            (FLEET, "fleet", "robots", ["robot_0", "robot_0"]),
            (FLEET, "fleet", "dispatch", "unknown"),
            (FLEET, "actor", "max_clients", 1),
            (FLEET, "gdn_bridge", "verify_checksum", False),
        ):
            raw = load_raw_yaml(path)
            raw[section][key] = value
            with self.subTest(key=key), patch("ora_ora.config.load_raw_yaml", return_value=raw):
                with self.assertRaises(ValueError):
                    load_deployment_config(path)

    def test_legacy_profiles(self):
        pair = self.plan(CONFIGS / "pair_2gpu_nvfp4.yaml")
        self.assertEqual(pair["deployment_mode"], "disagg_2gpu_1plus1")
        self.assertEqual(pair["actor"]["env"]["ORA_MIXED_PREFILL_W8A8"], "0")
        self.assertNotIn("fleet", pair)
        preview = CONFIGS / "single_gpu_actor_oh_my_gah_nvfp4.yaml"
        self.assertEqual(self.plan(preview, "oh-my-gah")["actor"]["runner_mode"], "direct_actor")
        with self.assertRaisesRegex(ValueError, "oh-my-gah"):
            self.plan(preview)
