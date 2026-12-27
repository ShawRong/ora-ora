"""CPU-only unit tests for YAML deployment configs, upstream Ora CLI parity, and `ora-ora` CLI."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from ora_ora.cli import _merge_role_env, _terminate_process_group, main as cli_main
from ora_ora.config import load_deployment_config

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
DRAFTER_ENV = {"ORA_MTP_DRAFTER_CKPT": "temporal_repeat", "DFLASH_SHORT_BLOCK": "6", "DFLASH_ACTION_SKIP": "1"}


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with patch("sys.stdout", buf):
        rc = cli_main(argv)
    return rc, buf.getvalue()


class TestConfigAndCli(unittest.TestCase):
    def test_cleanup_signals_workers_after_leader_exits(self) -> None:
        proc = Mock(pid=4321)
        proc.poll.return_value = 0
        with patch("ora_ora.cli.os.killpg") as killpg:
            _terminate_process_group(proc, grace_s=0)
        self.assertEqual(killpg.call_args_list, [call(proc.pid, signal.SIGTERM), call(proc.pid, signal.SIGKILL)])

    def test_01_all_yaml_configs_load_validate_and_match_upstream_ora_flags(self) -> None:
        expected_configs = {
            "pair_2gpu_nvfp4.yaml": ("nvfp4", "nvfp4", True),
            "pair_2gpu_mixed_nvfp4_fp8.yaml": ("nvfp4", "fp8", True),
            "pair_2gpu_fp8.yaml": ("fp8", "fp8", True),
            "pair_1gpu_colocated_nvfp4.yaml": ("nvfp4", "nvfp4", True),
            "single_gpu_actor_nvfp4.yaml": ("nvfp4", "nvfp4", False),
            "single_gpu_full_nvfp4.yaml": ("nvfp4", "nvfp4", False),
        }
        for filename, (exp_ap, exp_tp, exp_thk_enabled) in expected_configs.items():
            cfg = load_deployment_config(
                CONFIGS_DIR / filename,
                env={"ORA_MODEL_DIR": "/opt/ora-models", "ORA_MTP_DRAFTER_CKPT": "external"},
            )
            self.assertEqual(cfg.actor.precision, exp_ap)
            self.assertEqual(cfg.thinker.precision, exp_tp)
            self.assertEqual(cfg.thinker.enabled, exp_thk_enabled)
            self.assertEqual(cfg.target_arch, "sm_120a")
            self.assertTrue(cfg.actor.checkpoint.startswith("/opt/ora-models/"))

            plan = cfg.build_launch_plan()
            if filename.startswith("pair_2gpu_"):
                self.assertEqual(plan["actor"]["env"]["ORA_FSQ_DECODE_GPU"], "1")
            actor_cmd = plan["actor"]["cmd"]
            verifier = f"/opt/ora-models/dflash2-{exp_ap}"
            self.assertEqual(plan["actor"]["dflash2_checkpoint"], verifier)
            self.assertEqual(actor_cmd[actor_cmd.index("--dflash") + 1], verifier)
            self.assertIn(verifier, cfg.configured_checkpoints())
            self.assertNotIn("temporal_repeat", cfg.configured_checkpoints())
            self.assertEqual(plan["actor"]["mtp_enabled"], cfg.actor.action_only)
            if cfg.actor.action_only:
                self.assertTrue(DRAFTER_ENV.items() <= plan["actor"]["env"].items())
            else:
                self.assertTrue(DRAFTER_ENV.keys().isdisjoint(plan["actor"]["env"]))
            # Must use sys.executable + real upstream Ora flags (--checkpoint, NOT --model-path)
            self.assertEqual(actor_cmd[0], sys.executable)
            self.assertIn("--checkpoint", actor_cmd)
            self.assertNotIn("--model-path", actor_cmd)
            self.assertNotIn("--draft-model-path", actor_cmd)
            self.assertIn("--prefill-graph", actor_cmd)

            if exp_ap == "nvfp4":
                self.assertEqual(plan["actor"]["env"]["SGLANG_DISABLE_SILU_FP4_QUANT_FUSION"], "1")
                self.assertEqual(plan["actor"]["env"]["MIXED_DRAFT_CALIBRATION"], verifier + "/draft-calibration.json")

            if exp_thk_enabled:
                self.assertTrue(DRAFTER_ENV.keys().isdisjoint(plan["thinker"]["env"]))
                thk_cmd = plan["thinker"]["cmd"]
                self.assertEqual(thk_cmd[0], sys.executable)
                self.assertIn("--checkpoint", thk_cmd)
                self.assertIn("--dflash", thk_cmd)
                self.assertIn("--prefill-graph", thk_cmd)
                self.assertNotIn("--model-path", thk_cmd)
                self.assertNotIn("--draft-model-path", thk_cmd)
            else:
                # Single-GPU configs with gdn_mode="off" must NOT leak cross-GPU transport env vars
                self.assertEqual(cfg.gdn_bridge.gdn_mode, "off")
                self.assertNotIn("ORA_GDN_TRANSPORT", plan["actor"]["env"])

    def test_ordinary_is_the_default_and_blocks_inherited_experiments(self) -> None:
        inherited = {
            "ORA_PROFILE": "oh-my-gah",
            "ORA_MIXED_PREFILL_W8A8": "1",
            "ORA_MTP_DRAFTER_CKPT": "external",
            "DFLASH_SHORT_BLOCK": "99",
            "DFLASH_ACTION_SKIP": "0",
        }
        args = ["serve", "--config", str(CONFIGS_DIR / "pair_2gpu_nvfp4.yaml"), "--dry-run"]
        with patch.dict(os.environ, inherited), patch("sys.stderr", new_callable=io.StringIO) as err:
            rc, out = _run_cli(args)
            self.assertEqual(rc, 0)
            self.assertEqual(_run_cli([*args, "--profile", "ordinary"]), (rc, out))
            self.assertEqual(err.getvalue(), "")
            plan = json.loads(out)
            self.assertEqual(plan["runtime_profile"], "ordinary")
            self.assertEqual(plan["profile"], "P2_pair_2gpu")
            self.assertTrue(plan["actor"]["mtp_enabled"])
            for role in ("actor", "thinker"):
                env = _merge_role_env(plan[role]["env"])
                self.assertEqual(env["ORA_PROFILE"], "ordinary")
                self.assertEqual(env["ORA_MIXED_PREFILL_W8A8"], "0")
                actual = {key: env[key] for key in DRAFTER_ENV if key in env}
                self.assertEqual(actual, DRAFTER_ENV if role == "actor" else {})

    def test_implicit_defaults_and_explicit_opt_out(self) -> None:
        inherited = {**DRAFTER_ENV, "MIXED_DRAFT_CALIBRATION": "external"}
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, inherited), patch("sys.stderr", io.StringIO()):
            config = Path(td) / "actor.yaml"
            for profile in ("ordinary", "oh-my-gah"):
                args = ["serve", "--profile", profile, "--config", str(config), "--dry-run"]
                for yaml, flags, enabled in (
                    ("name: implicit", [], True),
                    ("name: implicit", ["--no-temporal-repeat"], False),
                    ("actor:\n  mtp_drafter:\n    enabled: false", [], False),
                    ("actor:\n  mtp_drafter:\n    enabled: false", ["--mtp-drafter", "temporal_repeat"], True),
                ):
                    with self.subTest(profile=profile, yaml=yaml, flags=flags):
                        config.write_text(yaml, encoding="utf-8")
                        rc, out = _run_cli([*args, *flags])
                        self.assertEqual(rc, 0)
                        plan = json.loads(out)
                        actor = plan["actor"]
                        self.assertEqual(actor["mtp_enabled"], enabled)
                        self.assertEqual("--dflash" in actor["cmd"], enabled)
                        self.assertEqual(bool(actor["dflash2_checkpoint"]), enabled)
                        env = _merge_role_env(actor["env"])
                        self.assertEqual("MIXED_DRAFT_CALIBRATION" in env, enabled)
                        if enabled:
                            self.assertTrue(DRAFTER_ENV.items() <= env.items())
                        else:
                            self.assertTrue(DRAFTER_ENV.keys().isdisjoint(env))
                        self.assertIn("--dflash", plan["thinker"]["cmd"])
                        self.assertTrue(DRAFTER_ENV.keys().isdisjoint(_merge_role_env(plan["thinker"]["env"])))

    def test_drafter_override_conflicts_and_empty_checkpoint(self) -> None:
        args = ["serve", "--dry-run", "--mtp-drafter"]
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            cli_main([*args, "temporal_repeat", "--no-temporal-repeat"])
        with patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertEqual(_run_cli([*args, " "])[0], 2)
            self.assertIn("temporal_repeat or a learned checkpoint path", err.getvalue())

    def test_ordinary_w8a8_requires_explicit_cli_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / "prefill.yaml"
            config.write_text("actor:\n  mixed_prefill_w8a8: true\n", encoding="utf-8")
            for flags, expected in (([], "0"), (["--fast-w8a8-prefill"], "1")):
                with patch("sys.stderr", new_callable=io.StringIO) as err:
                    rc, out = _run_cli(["serve", "--profile", "ordinary", "--config", str(config), "--dry-run", *flags])
                self.assertEqual(rc, 0)
                plan = json.loads(out)
                if flags:
                    self.assertIn("W8A8", plan["profile_notice"])
                    self.assertIn("Outputs may differ", err.getvalue())
                else:
                    self.assertIsNone(plan["profile_notice"])
                for role in ("actor", "thinker"):
                    self.assertEqual(plan[role]["env"]["ORA_PROFILE"], "ordinary")
                    self.assertEqual(plan[role]["env"]["ORA_MIXED_PREFILL_W8A8"], expected)

    def test_preview_keeps_colocation_notice_and_safety_guards(self) -> None:
        config = CONFIGS_DIR / "pair_1gpu_colocated_nvfp4.yaml"
        with patch("sys.stderr", new_callable=io.StringIO) as err:
            rc, out = _run_cli(["serve", "--profile", "oh-my-gah", "--config", str(config), "--dry-run"])
        self.assertEqual(rc, 0)
        plan = json.loads(out)
        self.assertEqual(plan["runtime_profile"], "oh-my-gah")
        self.assertIn("oh-my-gah", err.getvalue())
        self.assertIn("preview", err.getvalue().lower())
        self.assertIn("W8A16", err.getvalue())
        self.assertIn(plan["deployment_notice"], err.getvalue())
        self.assertTrue(plan["gpu_topology"]["serialized_startup_required"])
        self.assertTrue(plan["actor"]["mtp_enabled"])
        self.assertTrue(DRAFTER_ENV.items() <= plan["actor"]["env"].items())
        for role in ("actor", "thinker"):
            env = plan[role]["env"]
            self.assertEqual(env["ORA_PROFILE"], "oh-my-gah")
            self.assertEqual(env["ORA_MIXED_PREFILL_W8A8"], "0")
            self.assertEqual(env["SGLANG_DISABLE_SILU_FP4_QUANT_FUSION"], "1")
            self.assertEqual(env["ORA_GDN_VERIFY_CHECKSUM"], "1")

    def test_preview_announces_before_failed_preflight_and_never_launches(self) -> None:
        with patch("sys.stderr", new_callable=io.StringIO) as err, patch("ora_ora.cli.subprocess.Popen") as spawn:
            rc, _ = _run_cli(["serve", "--profile", "oh-my-gah", "--ora-serve-script", "/nonexistent/serve.py"])
        self.assertEqual(rc, 2)
        self.assertIn("preview", err.getvalue().lower())
        self.assertIn("Preflight check failed", err.getvalue())
        spawn.assert_not_called()

    def test_ordinary_rejects_external_actor_drafter_and_custom_checkpoints(self) -> None:
        for flag in ("--mtp-drafter", "--actor-checkpoint", "--thinker-checkpoint"):
            with self.subTest(flag=flag), patch("sys.stderr", new_callable=io.StringIO) as err:
                rc, out = _run_cli(["serve", "--profile", "ordinary", flag, "/custom/weights", "--dry-run"])
                self.assertEqual(rc, 2)
                self.assertEqual(out, "")
                self.assertTrue(err.getvalue())

    def test_ordinary_rejects_yaml_drafter_in_serve_and_doctor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / "drafter.yaml"
            config.write_text("actor:\n  mtp_drafter:\n    enabled: true\n    checkpoint: external\n", encoding="utf-8")
            with patch("sys.stderr", new_callable=io.StringIO) as err:
                rc, _ = _run_cli(["serve", "--config", str(config), "--dry-run"])
            self.assertEqual(rc, 2)
            self.assertIn("Learned Actor drafters require --profile oh-my-gah", err.getvalue())
            rc, out = _run_cli(["doctor", "--config", str(config)])
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads(out)["ready"])
            self.assertIn("--profile oh-my-gah", json.loads(out)["error"])

    def test_serve_rejects_topology_as_runtime_profile(self) -> None:
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as exc:
            cli_main(["serve", "--profile", "P2_pair_2gpu", "--dry-run"])
        self.assertEqual(exc.exception.code, 2)

    @patch("sys.stderr", new_callable=io.StringIO)
    def test_02_cli_serve_dry_run_asymmetric_model_dir_and_mtp(self, err: io.StringIO) -> None:
        rc, out = _run_cli(
            [
                "serve",
                "--profile",
                "oh-my-gah",
                "--config",
                str(CONFIGS_DIR / "pair_2gpu_nvfp4.yaml"),
                "--model-dir",
                "/srv/models",
                "--actor-precision",
                "nvfp4",
                "--thinker-precision",
                "fp8",
                "--mtp-drafter",
                "/srv/models/ora-mtp-fsq5",
                "--dry-run",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertIn("preview", err.getvalue().lower())
        plan = json.loads(out)
        self.assertEqual(plan["actor"]["precision"], "nvfp4")
        self.assertEqual(plan["thinker"]["precision"], "fp8")
        self.assertIn("/srv/models/policy-nvfp4", plan["actor"]["cmd"])
        self.assertIn("/srv/models/policy-fp8", plan["thinker"]["cmd"])
        self.assertIn("/srv/models/dflash2-fp8", plan["thinker"]["cmd"])
        self.assertTrue(plan["precision_compatibility"]["asymmetric"])
        self.assertTrue(plan["actor"]["mtp_enabled"])
        self.assertEqual(plan["actor"]["env"]["ORA_MTP_DRAFTER_CKPT"], "/srv/models/ora-mtp-fsq5")
        self.assertEqual(plan["actor"]["env"]["DFLASH_SHORT_BLOCK"], "6")

    def test_03_doctor_config_fails_closed_when_upstream_ora_missing(self) -> None:
        # Without upstream Ora runtime installed, doctor --config MUST return non-zero (1)
        rc_fail, out_fail = _run_cli(
            [
                "doctor",
                "--config",
                str(CONFIGS_DIR / "pair_2gpu_nvfp4.yaml"),
                "--ora-serve-script",
                "/nonexistent/Ora/serving/sglang/serve.py",
            ]
        )
        self.assertEqual(rc_fail, 1)
        doc_fail = json.loads(out_fail)
        self.assertFalse(doc_fail["ready"])
        self.assertFalse(doc_fail["serving_runtime"]["ready"])
        self.assertGreater(len(doc_fail["serving_runtime"]["missing_items"]), 0)

        # Standalone doctor without --config still works on CPU
        rc_doc, out_doc = _run_cli(["doctor"])
        self.assertEqual(rc_doc, 0)
        doc_json = json.loads(out_doc)
        self.assertTrue(doc_json["python_ge_3_12"])
        self.assertEqual(doc_json["target_hardware"], "NVIDIA GeForce RTX 5090 (sm_120a)")
        self.assertCountEqual(doc_json["sm120_hot_kernels"], ["fp8_linear_gemm", "nvfp4_mlp_gemm_silu_quant"])

    def test_04_unknown_yaml_key_rejected_strictly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_yaml = Path(td) / "bad.yaml"
            bad_yaml.write_text("name: bad\nunknown_top_key: 123\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_deployment_config(bad_yaml)

    def test_05_single_gpu_full_nvfp4_launch_plan(self) -> None:
        rc, out = _run_cli(
            [
                "serve",
                "--config",
                str(CONFIGS_DIR / "single_gpu_full_nvfp4.yaml"),
                "--dry-run",
            ]
        )
        self.assertEqual(rc, 0)
        plan = json.loads(out)
        self.assertEqual(plan["profile"], "P1_unified_1gpu")
        self.assertIsNone(plan["thinker"])
        self.assertEqual(plan["actor"]["gpu_id"], 0)
        self.assertEqual(plan["actor"]["precision"], "nvfp4")
        self.assertNotIn("--action-only", plan["actor"]["cmd"])
        self.assertIn("--checkpoint", plan["actor"]["cmd"])
        self.assertIn("--dflash", plan["actor"]["cmd"])
        self.assertIn("--max-clients", plan["actor"]["cmd"])
        self.assertIn("MIXED_DRAFT_CALIBRATION", plan["actor"]["env"])
        self.assertEqual(plan["actor"]["env"]["SGLANG_DISABLE_SILU_FP4_QUANT_FUSION"], "1")

    def test_cli_commands(self) -> None:
        with patch("sys.stdout", new_callable=io.StringIO) as out, self.assertRaises(SystemExit) as exc:
            cli_main(["--help"])
        self.assertEqual(exc.exception.code, 0)
        commands = out.getvalue().split("{", 1)[1].split("}", 1)[0]
        self.assertCountEqual(commands.split(","), ["install-overlay", "serve", "doctor"])

    def test_doctor_reports_configured_bridge(self) -> None:
        with patch.dict(os.environ, {"ORA_GDN_TRANSPORT": "ogdn1_file"}):
            rc, out = _run_cli(["doctor"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["gdn_transport_selection"]["selected"], "ogdn1_file")
            for filename, expected in (("pair_2gpu_nvfp4.yaml", "pinned_shm"), ("single_gpu_full_nvfp4.yaml", None)):
                _, out = _run_cli(["doctor", "--config", str(CONFIGS_DIR / filename)])
                selection = json.loads(out)["gdn_transport_selection"]
                self.assertEqual(selection and selection["selected"], expected)

    def test_file_transport_reaches_both_roles(self) -> None:
        rc, out = _run_cli(["serve", "--transport", "ogdn1_file", "--dry-run"])
        self.assertEqual(rc, 0)
        plan = json.loads(out)
        self.assertEqual(plan["gdn_bridge"]["transport"], "ogdn1_file")
        for role in ("actor", "thinker"):
            self.assertEqual(plan[role]["env"]["ORA_GDN_TRANSPORT"], "ogdn1_file")

    def test_invalid_transport_rejected_by_config_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / "invalid.yaml"
            config.write_text("gdn_bridge:\n  transport: unknown\n", encoding="utf-8")
            rc, out = _run_cli(["doctor", "--config", str(config)])
            self.assertEqual(rc, 1)
            self.assertIn("gdn_bridge.transport", json.loads(out)["error"])
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as exc:
            cli_main(["serve", "--transport", "unknown", "--dry-run"])
        self.assertEqual(exc.exception.code, 2)

    def test_06_download_script_dry_run(self) -> None:
        script = REPO_ROOT / "scripts" / "download_models.sh"
        res_syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(res_syn.returncode, 0, msg=res_syn.stderr)
        res_dry = subprocess.run(
            ["bash", str(script), "--precision", "mixed_nvfp4_fp8", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_dry.returncode, 0, msg=res_dry.stderr)
        self.assertIn("Amazon-FAR/Ora-NVFP4", res_dry.stdout)
        self.assertIn("Amazon-FAR/Ora-DFlash2-NVFP4", res_dry.stdout)
        self.assertIn("Amazon-FAR/Ora-DFlash2-FP8", res_dry.stdout)

    def test_07_single_gpu_colocated_1plus1_plan_and_doctor(self) -> None:
        cfg_path = CONFIGS_DIR / "pair_1gpu_colocated_nvfp4.yaml"
        err_buf = io.StringIO()
        with patch("sys.stderr", err_buf):
            rc, out = _run_cli(["serve", "--config", str(cfg_path), "--dry-run"])
        self.assertEqual(rc, 0)
        plan = json.loads(out)
        expected_notice = plan["deployment_notice"]
        self.assertEqual(plan["deployment_mode"], "colocated_1gpu_1plus1")
        self.assertIn("GPU 0", expected_notice)
        self.assertIn("ran out of memory on a 32 GB RTX 5090", expected_notice)
        self.assertIn("shared-weight worker", expected_notice)
        self.assertIn(expected_notice, err_buf.getvalue())
        self.assertEqual(plan["gpu_topology"]["required_gpus"], 1)
        self.assertTrue(plan["gpu_topology"]["colocated_single_gpu"])
        self.assertEqual(plan["gpu_topology"]["min_vram_gb_per_gpu"], 32)
        self.assertEqual(plan["actor"]["gpu_id"], 0)
        self.assertEqual(plan["thinker"]["gpu_id"], 0)
        self.assertEqual(plan["actor"]["ws_url"], "ws://127.0.0.1:18072/")
        self.assertEqual(plan["thinker"]["ws_url"], "ws://127.0.0.1:18073/")
        self.assertIn("--mem-fraction", plan["actor"]["cmd"])
        self.assertIn("0.4", plan["actor"]["cmd"])
        self.assertIn("--max-context-tokens", plan["actor"]["cmd"])
        self.assertIn("8192", plan["actor"]["cmd"])
        self.assertIn("--mem-fraction", plan["thinker"]["cmd"])
        self.assertIn("0.44", plan["thinker"]["cmd"])
        self.assertIn("--chunked-prefill", plan["thinker"]["cmd"])
        self.assertIn("256", plan["thinker"]["cmd"])
        self.assertTrue(plan["gpu_topology"]["serialized_startup_required"])
        self.assertEqual(plan["actor"]["env"]["ORA_GDN_TRANSPORT"], "pinned_shm")
        self.assertEqual(plan["actor"]["env"]["ORA_FSQ_DECODE_GPU"], "1")

        # doctor --config reports 1 required GPU (>= 32 GB) and co-located notice
        rc_doc, out_doc = _run_cli(
            ["doctor", "--config", str(cfg_path), "--ora-serve-script", "/nonexistent/serve.py"]
        )
        self.assertEqual(rc_doc, 1)
        doc = json.loads(out_doc)
        self.assertEqual(doc["deployment_notice"], expected_notice)
        self.assertEqual(doc["gpu_topology"]["required_gpus"], 1)
        self.assertTrue(doc["gpu_topology"]["colocated_single_gpu"])
        self.assertEqual(doc["gpu_topology"]["min_vram_gb_per_gpu"], 32)

        # Validation rejects over-allocated co-located VRAM (> 0.95 combined)
        cfg = load_deployment_config(cfg_path)
        cfg.actor.mem_fraction_static = 0.50
        cfg.thinker.mem_fraction_static = 0.50
        with self.assertRaises(ValueError):
            cfg.validate()


if __name__ == "__main__":
    unittest.main()
