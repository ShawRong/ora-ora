# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the 4 flagship NVFP4 YAML configs, CLI launch plans, and `ora-ora doctor`."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

from ora_ora import __version__, cli
from ora_ora.cli import _merge_role_env, _terminate_process_group, main as cli_main
from ora_ora.config import DeploymentConfig, load_deployment_config, load_raw_yaml
from ora_ora.coordinator import MultiActorHub
from ora_ora.serving import mtp_action_drafter as mtp
from ora_ora.serving.single_gpu_dual_role import DualRoleConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
DRAFTER_ENV = {"ORA_MTP_DRAFTER_CKPT": "temporal_repeat", "DFLASH_SHORT_BLOCK": "6", "DFLASH_ACTION_SKIP": "1"}
PAIR = CONFIGS_DIR / "pair_2gpu_nvfp4.yaml"
SINGLE_ACTOR = CONFIGS_DIR / "single_gpu_actor_nvfp4.yaml"
SHARED = CONFIGS_DIR / "single_gpu_shared_1plus1_nvfp4.yaml"
FLEET = CONFIGS_DIR / "fleet_1plus2_nvfp4.yaml"


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with patch("sys.stdout", buf), patch("sys.stderr", io.StringIO()):
        rc = cli_main(argv)
    return rc, buf.getvalue()


def _dry_run(*args: str) -> dict:
    output, errors = io.StringIO(), io.StringIO()
    with redirect_stdout(output), redirect_stderr(errors), patch.object(cli.subprocess, "Popen") as launch:
        rc = cli_main(["serve", "--dry-run", *args])
        launch.assert_not_called()
    if rc:
        raise ValueError(errors.getvalue())
    return json.loads(output.getvalue())


class TestConfigAndCli(unittest.TestCase):
    def test_release_version_and_only_four_flagship_nvfp4_configs_exist(self) -> None:
        self.assertEqual(__version__, "0.5.0")
        yamls = sorted(p.name for p in CONFIGS_DIR.glob("*.yaml"))
        self.assertEqual(
            yamls,
            [
                "fleet_1plus2_nvfp4.yaml",
                "pair_2gpu_nvfp4.yaml",
                "single_gpu_actor_nvfp4.yaml",
                "single_gpu_shared_1plus1_nvfp4.yaml",
            ],
        )

    def test_cleanup_signals_workers_after_leader_exits(self) -> None:
        proc = Mock(pid=4321)
        proc.poll.return_value = 0
        with patch("ora_ora.cli.os.killpg") as killpg:
            _terminate_process_group(proc, grace_s=0)
        self.assertEqual(killpg.call_args_list, [call(proc.pid, signal.SIGTERM), call(proc.pid, signal.SIGKILL)])

    def test_pair_and_single_actor_work_with_both_ordinary_and_oh_my_gah(self) -> None:
        for path, has_thinker in ((PAIR, True), (SINGLE_ACTOR, False)):
            with self.subTest(config=path.name):
                # 1. --profile ordinary -> SGLang Actor + DFlash2 + TemporalRepeat
                ord_plan = _dry_run("--profile", "ordinary", "--config", str(path))
                self.assertEqual(ord_plan["runtime_profile"], "ordinary")
                self.assertIsNone(ord_plan["profile_notice"])
                self.assertEqual(ord_plan["actor"]["runner_mode"], "sglang")
                self.assertTrue(ord_plan["actor"]["cmd"][1].endswith("serve.py"))
                self.assertTrue(DRAFTER_ENV.items() <= ord_plan["actor"]["env"].items())
                self.assertEqual(ord_plan["actor"]["env"]["SGLANG_DISABLE_SILU_FP4_QUANT_FUSION"], "1")
                self.assertIn("--dflash", ord_plan["actor"]["cmd"])
                if has_thinker:
                    self.assertIsNotNone(ord_plan["thinker"])
                    self.assertTrue(DRAFTER_ENV.keys().isdisjoint(ord_plan["thinker"]["env"]))
                    self.assertEqual(ord_plan["actor"]["env"]["ORA_FSQ_DECODE_GPU"], "1")
                else:
                    self.assertIsNone(ord_plan["thinker"])
                    self.assertNotIn("ORA_GDN_TRANSPORT", ord_plan["actor"]["env"])

                # 2. --profile oh-my-gah -> automatically selects DirectActor strict W8A16!
                omg_plan = _dry_run("--profile", "oh-my-gah", "--config", str(path), "--model-dir", "/opt/models")
                self.assertEqual(omg_plan["runtime_profile"], "oh-my-gah")
                self.assertIn("W8A16", omg_plan["profile_notice"])
                self.assertEqual(omg_plan["actor"]["runner_mode"], "direct_actor")
                self.assertEqual(omg_plan["actor"]["cmd"][1:3], ["-m", "ora_ora.serving.direct_actor_runtime"])
                self.assertNotIn("--dflash", omg_plan["actor"]["cmd"])
                self.assertEqual(omg_plan["actor"]["env"]["ORA_MTP_DRAFTER_CKPT"], "temporal_repeat")
                self.assertNotIn("DFLASH_SHORT_BLOCK", omg_plan["actor"]["env"])

                # 3. --profile oh-my-gah --actor-runner sglang -> explicitly falls back to SGLang Actor
                sgl_plan = _dry_run("--profile", "oh-my-gah", "--config", str(path), "--actor-runner", "sglang")
                self.assertEqual(sgl_plan["actor"]["runner_mode"], "sglang")
                self.assertIn("--dflash", sgl_plan["actor"]["cmd"])
                self.assertEqual(sgl_plan["actor"]["env"]["DFLASH_ACTION_SKIP"], "1")

    def test_ordinary_is_default_and_blocks_inherited_experiments(self) -> None:
        inherited = {
            "ORA_PROFILE": "oh-my-gah",
            "ORA_MTP_DRAFTER_CKPT": "external",
            "DFLASH_SHORT_BLOCK": "99",
            "DFLASH_ACTION_SKIP": "0",
        }
        with patch.dict(os.environ, inherited):
            plan = _dry_run("--config", str(PAIR))
            self.assertEqual(plan["runtime_profile"], "ordinary")
            self.assertEqual(plan["actor"]["runner_mode"], "sglang")
            for role in ("actor", "thinker"):
                env = _merge_role_env(plan[role]["env"])
                self.assertEqual(env["ORA_PROFILE"], "ordinary")
                actual = {key: env[key] for key in DRAFTER_ENV if key in env}
                self.assertEqual(actual, DRAFTER_ENV if role == "actor" else {})

    def test_implicit_defaults_and_drafter_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / "actor.yaml"
            for profile in ("ordinary", "oh-my-gah"):
                for yaml, flags, enabled in (
                    ("name: implicit", [], True),
                    ("name: implicit", ["--no-temporal-repeat"], False),
                    ("actor:\n  mtp_drafter:\n    enabled: false", [], False),
                    ("actor:\n  mtp_drafter:\n    enabled: false", ["--mtp-drafter", "temporal_repeat"], True),
                ):
                    with self.subTest(profile=profile, yaml=yaml, flags=flags):
                        config.write_text(yaml, encoding="utf-8")
                        plan = _dry_run("--profile", profile, "--config", str(config), *flags)
                        self.assertEqual(plan["actor"]["mtp_enabled"], enabled)

        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            cli_main(["serve", "--dry-run", "--mtp-drafter", "temporal_repeat", "--no-temporal-repeat"])
        with patch("sys.stderr", new_callable=io.StringIO) as err:
            rc = cli_main(["serve", "--dry-run", "--mtp-drafter", " "])
            self.assertEqual(rc, 2)
            self.assertIn("temporal_repeat or a learned checkpoint path", err.getvalue())

    def test_ordinary_rejects_custom_checkpoints_and_learned_drafters(self) -> None:
        for flag in ("--mtp-drafter", "--actor-checkpoint", "--thinker-checkpoint"):
            with self.subTest(flag=flag), patch("sys.stderr", io.StringIO()):
                rc, out = _run_cli(["serve", "--profile", "ordinary", flag, "/custom/weights", "--dry-run"])
                self.assertEqual((rc, out), (2, ""))

        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / "drafter.yaml"
            config.write_text("actor:\n  mtp_drafter:\n    enabled: true\n    checkpoint: external\n", encoding="utf-8")
            rc, _ = _run_cli(["serve", "--config", str(config), "--dry-run"])
            self.assertEqual(rc, 2)
            rc, out = _run_cli(["doctor", "--config", str(config)])
            self.assertEqual(rc, 1)
            self.assertIn("--profile oh-my-gah", json.loads(out)["error"])

    def test_shared_worker_and_fleet_launch_plans(self) -> None:
        shared_plan = _dry_run("--profile", "oh-my-gah", "--config", str(SHARED))
        worker = DualRoleConfig.from_yaml(SHARED)
        self.assertTrue(worker.actor_config().temporal_repeat)
        self.assertEqual(DualRoleConfig(**shared_plan["shared_worker"]), worker)
        self.assertEqual(shared_plan["gpu_topology"]["required_gpus"], 1)
        self.assertEqual(shared_plan["gdn_bridge"]["transport"], "d2d")
        self.assertEqual(shared_plan["env"]["ORA_ACTION_HEAD_ALL_STEPS"], "0")
        self.assertNotIn("thinker", shared_plan)
        with self.assertRaisesRegex(ValueError, "oh-my-gah"):
            _dry_run("--profile", "ordinary", "--config", str(SHARED))
        with self.assertRaisesRegex(ValueError, "no separate server overrides"):
            _dry_run("--profile", "oh-my-gah", "--config", str(SHARED), "--no-temporal-repeat")

        for profile in ("ordinary", "oh-my-gah"):
            fleet_plan = _dry_run("--profile", profile, "--config", str(FLEET))
            self.assertEqual(fleet_plan["actor"]["runner_mode"], "sglang")
            self.assertEqual(fleet_plan["coordinator"]["class"], "ora_ora.coordinator.MultiActorHub")
            hub = MultiActorHub(2, think=AsyncMock(), shm_root=Path(fleet_plan["gdn_bridge"]["shm_root"]))
            self.assertEqual(fleet_plan["fleet"]["robots"], list(hub.robot_ids))
            self.assertEqual(fleet_plan["thinker"]["max_text_tokens"], 96)
            self.assertEqual([fleet_plan[role]["gpu_id"] for role in ("actor", "thinker")], [1, 6])

        # Fleet drafts remain private per robot
        first, second = fleet_plan["fleet"]["robots"]
        self.addCleanup(mtp.reset_session)
        mtp._record_prev_fsq(first, [1] * 5)
        mtp._record_prev_fsq(second, [2] * 5)
        self.assertEqual(mtp.repeat_slots(first), [mtp.FSQ_BASE + 1] * 5)
        mtp.reset_session(first)
        self.assertEqual(mtp.repeat_slots(first), [-1] * 5)
        self.assertEqual(mtp.repeat_slots(second), [mtp.FSQ_BASE + 2] * 5)

    def test_invalid_yaml_keys_and_topologies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_yaml = Path(td) / "bad.yaml"
            bad_yaml.write_text("name: bad\nunknown_top_key: 123\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_deployment_config(bad_yaml)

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

    def test_doctor_and_cli_commands(self) -> None:
        rc_fail, out_fail = _run_cli(["doctor", "--config", str(PAIR), "--ora-serve-script", "/nonexistent/serve.py"])
        self.assertEqual(rc_fail, 1)
        doc_fail = json.loads(out_fail)
        self.assertFalse(doc_fail["ready"])
        self.assertFalse(doc_fail["serving_runtime"]["ready"])
        self.assertTrue(doc_fail["serving_runtime"]["thinker_sm120_overlay_available"])

        rc_doc, out_doc = _run_cli(["doctor"])
        self.assertEqual(rc_doc, 0)
        doc_json = json.loads(out_doc)
        self.assertTrue(doc_json["python_ge_3_12"])
        self.assertEqual(doc_json["target_hardware"], "NVIDIA GeForce RTX 5090 (sm_120a)")
        self.assertIn("w4a4_decode_sm120", doc_json["sm120_hot_kernels"])

        with patch("sys.stdout", new_callable=io.StringIO) as out, self.assertRaises(SystemExit) as exc:
            cli_main(["--help"])
        self.assertEqual(exc.exception.code, 0)
        commands = out.getvalue().split("{", 1)[1].split("}", 1)[0]
        self.assertCountEqual(commands.split(","), ["install-overlay", "serve", "doctor"])

    def test_live_launch_preflight_and_cleanup(self) -> None:
        for config, count in ((SINGLE_ACTOR, 1), (PAIR, 2)):
            with self.subTest(config=config), patch.object(cli, "inspect_serving_runtime") as inspect, \
                    patch.object(cli.signal, "signal"), patch.object(cli.subprocess, "Popen") as launch, \
                    patch.object(cli, "_terminate_process_group") as terminate, \
                    redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                inspect.return_value.ready = True
                launch.return_value.wait.return_value = 0
                self.assertEqual(cli.main(["serve", "--profile", "oh-my-gah", "--config", str(config)]), 0)
                self.assertNotIn("temporal_repeat", inspect.call_args.kwargs["checkpoints"])
                self.assertEqual(launch.call_count, count)
                self.assertEqual(terminate.call_count, count)
                for c in launch.call_args_list:
                    self.assertTrue(c.kwargs["start_new_session"])

    def test_download_script_dry_run(self) -> None:
        script = REPO_ROOT / "scripts" / "download_models.sh"
        res_syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(res_syn.returncode, 0, msg=res_syn.stderr)
        res_dry = subprocess.run(
            ["bash", str(script), "--precision", "nvfp4", "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(res_dry.returncode, 0, msg=res_dry.stderr)
        self.assertIn("Amazon-FAR/Ora-NVFP4", res_dry.stdout)
        self.assertIn("Amazon-FAR/Ora-DFlash2-NVFP4", res_dry.stdout)


if __name__ == "__main__":
    unittest.main()
