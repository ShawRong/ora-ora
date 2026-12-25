"""CPU-only launch, hook and session tests for the preview profile."""

import asyncio
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from ora_ora import cli
from ora_ora.config import DeploymentConfig, load_deployment_config
from ora_ora.serving import direct_actor_server, mtp_action_drafter as mtp, overlay_hooks
from ora_ora.serving.preview_hooks import install_norm, install_vision
from ora_ora.serving.sm120_static_dispatch import install_sglang_fp8_hook

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PAIR = CONFIGS / "pair_2gpu_oh_my_gah_nvfp4.yaml"
SINGLE = CONFIGS / "single_gpu_actor_oh_my_gah_nvfp4.yaml"
FLAGS = ("ORA_VIT_FP8", "ORA_FUSED_NORM_NVFP4", "ORA_FP8_DUAL_PASS")


def dry_run(*args):
    output, errors = StringIO(), StringIO()
    with redirect_stdout(output), redirect_stderr(errors):
        rc = cli.main(["serve", "--dry-run", *args])
    if rc:
        raise ValueError(errors.getvalue())
    return json.loads(output.getvalue())


class TestLaunch(unittest.TestCase):
    def test_default_pair_without_yaml(self):
        for profile in ("ordinary", "oh-my-gah"):
            plan = dry_run("--profile", profile)
            actor = plan["actor"]
            self.assertTrue(actor["mtp_enabled"])
            self.assertEqual(actor["env"]["ORA_MTP_DRAFTER_CKPT"], "temporal_repeat")
            self.assertEqual(actor["env"]["DFLASH_SHORT_BLOCK"], "6")
            self.assertEqual(actor["env"]["DFLASH_ACTION_SKIP"], "1")
            self.assertEqual(Path(actor["dflash2_checkpoint"]).name, "dflash2-nvfp4")
            self.assertNotIn("DFLASH_ACTION_SKIP", plan["thinker"]["env"])

    def test_ordinary_defaults_to_temporal_repeat(self):
        with patch.dict(os.environ, {**dict.fromkeys(FLAGS, "1"), "ORA_MTP_DRAFTER_CKPT": "external"}):
            plan = dry_run("--config", str(PAIR), "--actor-runner", "sglang")
            self.assertEqual(plan["runtime_profile"], "ordinary")
            self.assertTrue(plan["actor"]["mtp_enabled"])
            self.assertEqual(plan["actor"]["env"]["ORA_MTP_DRAFTER_CKPT"], "temporal_repeat")
            self.assertEqual(plan["actor"]["env"]["DFLASH_SHORT_BLOCK"], "6")
            self.assertEqual(plan["actor"]["env"]["DFLASH_ACTION_SKIP"], "1")
            for key in ("actor", "thinker"):
                env = cli._merge_role_env(plan[key]["env"])
                self.assertEqual(env["ORA_MIXED_PREFILL_W8A8"], "0")
                self.assertEqual("ORA_MTP_DRAFTER_CKPT" in env, key == "actor")
                self.assertFalse(set(FLAGS).intersection(env))
                self.assertTrue(plan[key]["cmd"][1].endswith("serve.py"))

    def test_pair_preview(self):
        plan = dry_run("--profile", "oh-my-gah", "--config", str(PAIR), "--model-dir", "/opt/models")
        actor = plan["actor"]
        self.assertEqual(actor["runner_mode"], "direct_actor")
        self.assertEqual(actor["cmd"][1:3], ["-m", "ora_ora.serving.direct_actor_runtime"])
        self.assertNotIn("--dflash", actor["cmd"])
        self.assertEqual(actor["env"]["ORA_MTP_DRAFTER_CKPT"], "temporal_repeat")
        self.assertNotIn("ORA_MTP_DRAFTER_CKPT", plan["thinker"]["env"])
        self.assertIn("/opt/models/dflash2-nvfp4", plan["thinker"]["cmd"])
        for role in (actor, plan["thinker"]):
            self.assertEqual(role["env"]["ORA_MIXED_PREFILL_W8A8"], "1")
            self.assertEqual(role["env"]["ORA_VIT_FP8"], "0")
            self.assertEqual(role["env"]["ORA_FUSED_NORM_NVFP4"], "1")
            self.assertEqual(role["env"]["ORA_FP8_DUAL_PASS"], "1")
        # Opting back into SGLang Actor keeps DFlash2 + short-block action skip wired
        sgl_plan = dry_run("--profile", "oh-my-gah", "--config", str(PAIR), "--actor-runner", "sglang", "--model-dir", "/opt/models")
        self.assertEqual(sgl_plan["actor"]["runner_mode"], "sglang")
        self.assertEqual(sgl_plan["actor"]["env"]["DFLASH_ACTION_SKIP"], "1")
        self.assertEqual(sgl_plan["actor"]["env"]["DFLASH_SHORT_BLOCK"], "6")
        self.assertIn("/opt/models/dflash2-nvfp4", sgl_plan["actor"]["cmd"])

    def test_runner_switch_rederives_checkpoints(self):
        cfg = load_deployment_config(SINGLE, env={"ORA_MODEL_DIR": "/opt/weights"})
        self.assertEqual(cfg.configured_checkpoints(), ["/opt/weights/policy-nvfp4"])
        cfg.actor.runner_mode = "sglang"
        self.assertEqual(cfg.configured_checkpoints(), ["/opt/weights/policy-nvfp4", "/opt/weights/dflash2-nvfp4"])
        cfg.actor.dflash2_checkpoint = "/opt/draft"
        self.assertIn("/opt/draft", cfg.build_launch_plan(runtime_profile="oh-my-gah")["actor"]["cmd"])
        plan = dry_run("--profile", "oh-my-gah", "--config", str(SINGLE), "--actor-runner", "sglang")
        self.assertIn("--dflash", plan["actor"]["cmd"])
        self.assertIsNone(plan["thinker"])

    def test_verifier_follows_policy_overrides_and_opt_out(self):
        for profile in ("ordinary", "oh-my-gah"):
            plan = dry_run("--profile", profile, "--actor-precision", "fp8", "--model-dir", "/opt/models")
            self.assertIn("/opt/models/dflash2-fp8", plan["actor"]["cmd"])
            self.assertNotIn("MIXED_DRAFT_CALIBRATION", plan["actor"]["env"])
            self.assertIn("/opt/models/dflash2-nvfp4", plan["thinker"]["cmd"])
        cfg = load_deployment_config(CONFIGS / "single_gpu_actor_nvfp4.yaml")
        cfg.actor.mtp_drafter.enabled = False
        self.assertEqual(cfg.configured_checkpoints(), [cfg.actor.checkpoint])
        direct = dry_run("--profile", "oh-my-gah", "--config", str(SINGLE), "--no-temporal-repeat")
        self.assertFalse(direct["actor"]["mtp_enabled"])
        self.assertNotIn("ORA_MTP_DRAFTER_CKPT", direct["actor"]["env"])

    def test_direct_command_parses(self):
        plan = dry_run("--profile", "oh-my-gah", "--config", str(PAIR), "--actor-runner", "direct_actor")
        role = plan["actor"]
        self.assertEqual(role["cmd"][1:3], ["-m", "ora_ora.serving.direct_actor_runtime"])
        self.assertNotIn("--dflash", role["cmd"])
        self.assertNotIn("DFLASH_SHORT_BLOCK", role["env"])
        self.assertIn("--dflash", plan["thinker"]["cmd"])
        args = direct_actor_server.parse_args(role["cmd"][3:])
        self.assertEqual(args.max_context_tokens, 24576)
        self.assertEqual(args.mem_fraction, 0.72)
        self.assertEqual(args.max_clients, 1)
        self.assertIn("serving/sglang", role["env"]["PYTHONPATH"].split(os.pathsep))

    def test_profile_and_selective_opt_out(self):
        cfg = DeploymentConfig()
        self.assertFalse(cfg.actor.vit_fp8)
        self.assertFalse(cfg.thinker.vit_fp8)
        cfg.actor.vit_fp8 = True
        cfg.thinker.opt_kernels = False
        plan = cfg.build_launch_plan(runtime_profile="oh-my-gah")
        self.assertEqual([plan["actor"]["env"][f] for f in FLAGS], ["1", "1", "1"])
        self.assertEqual([plan["thinker"]["env"][f] for f in FLAGS], ["0", "0", "0"])
        for switch, wanted in (("--no-fast-w8a8-prefill", "0"), ("--fast-w8a8-prefill", "1")):
            plan = dry_run("--profile", "oh-my-gah", switch, "--mtp-drafter", "temporal_repeat")
            self.assertIn("W8A8" if wanted == "1" else "W8A16", plan["profile_notice"])
            self.assertIn("preview", plan["profile_notice"])
            for role in ("actor", "thinker"):
                self.assertEqual(plan[role]["env"]["ORA_MIXED_PREFILL_W8A8"], wanted)
                self.assertEqual(plan[role]["env"]["ORA_VIT_FP8"], "0")
                self.assertEqual(plan[role]["env"]["ORA_FUSED_NORM_NVFP4"], "1")
                self.assertEqual(plan[role]["env"]["ORA_FP8_DUAL_PASS"], "1")

    def test_invalid_modes(self):
        for switches in (["--actor-runner", "direct_actor"], ["--mtp-drafter", "model.pt"],
                         ["--profile", "oh-my-gah", "--config", str(SINGLE), "--actor-precision", "fp8"],
                         ["--profile", "oh-my-gah", "--config", str(SINGLE), "--mtp-drafter", "model.pt"]):
            with self.subTest(args=switches), self.assertRaises(ValueError):
                dry_run(*switches)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            dry_run("--actor-runner", "unsupported")
        for actor in ({"runner_mode": "unknown"}, {"vit_fp8": "false"}):
            with patch("ora_ora.config.load_raw_yaml", return_value={"actor": actor}), self.assertRaises(ValueError):
                load_deployment_config(SINGLE)

    def test_live_launch_preflight_and_cleanup(self):
        for config, count in ((SINGLE, 1), (PAIR, 2)):
            with self.subTest(config=config), patch.object(cli, "inspect_serving_runtime") as inspect, \
                    patch.object(cli.signal, "signal"), patch.object(cli.subprocess, "Popen") as launch, \
                    patch.object(cli, "_terminate_process_group") as terminate, \
                    redirect_stderr(StringIO()), redirect_stdout(StringIO()):
                inspect.return_value.ready = True
                launch.return_value.wait.return_value = 0
                self.assertEqual(cli.main(["serve", "--profile", "oh-my-gah", "--config", str(config)]), 0)
                self.assertNotIn("temporal_repeat", inspect.call_args.kwargs["checkpoints"])
                self.assertEqual(launch.call_count, count)
                self.assertEqual(terminate.call_count, count)
                for call in launch.call_args_list:
                    self.assertTrue(call.kwargs["start_new_session"])
                    self.assertEqual(call.kwargs["env"]["ORA_VIT_FP8"], "0")
                    self.assertEqual(call.kwargs["env"]["ORA_FUSED_NORM_NVFP4"], "1")


class TestPreviewHooks(unittest.TestCase):
    def test_session_history_and_reset(self):
        self.addCleanup(mtp.reset_session)
        self.assertTrue(mtp.is_temporal_repeat(" TEMPORAL_REPEAT "))
        self.assertFalse(mtp.is_temporal_repeat("learned.pt"))
        req = SimpleNamespace(rid="episode:3")
        self.assertEqual(mtp._resolve_session_id(req, 0), "episode")
        mtp._record_prev_fsq("episode", list(range(5)))
        mtp._record_prev_fsq("other", list(range(5)))
        self.assertEqual(mtp.repeat_slots("episode"), [mtp.FSQ_BASE + i for i in range(5)])
        mtp.reset_session("episode")
        self.assertEqual(mtp.repeat_slots("episode"), [-1] * 5)
        self.assertNotIn("episode", mtp._SESSION_PREV_FSQ)
        self.assertIn("other", mtp._SESSION_PREV_FSQ)

    def test_dflash_draft_only_when_requested(self):
        for name in ("", "temporal_repeat"):
            original = Mock()
            module = SimpleNamespace(_forced_suffix=Mock(), _skip_draft=original)
            with patch.dict(os.environ, ORA_MTP_DRAFTER_CKPT=name):
                overlay_hooks._patch_dflash_serving_patches_module(module)
                self.assertEqual(module._skip_draft is original, not name)
                fn = module._skip_draft
                overlay_hooks._patch_dflash_serving_patches_module(module)
                self.assertIs(module._skip_draft, fn)

    def test_draft_uses_only_verified_action_columns(self):
        self.addCleanup(mtp.reset_session)
        req = SimpleNamespace(session_id="robot", output_ids=[mtp.FSQ_BASE + n for n in range(5)])
        fake = MagicMock()
        fake.tensor.side_effect = lambda values, **kw: SimpleTensor(values)

        class SimpleTensor(list):
            def tolist(self):
                return list(self)

        def draft(request):
            batch = SimpleNamespace(reqs=[request])
            fake.full.return_value = MagicMock()
            return mtp.draft_action_slots(batch, block=6, device="cpu")

        with patch.dict(os.environ, ORA_MTP_DRAFTER_CKPT="temporal_repeat"), \
                patch.dict(sys.modules, torch=fake), patch.object(mtp, "_get_model") as load:
            draft(req)
            next_req = SimpleNamespace(session_id="robot", output_ids=[mtp.FSQ_BASE])
            slots = draft(next_req)
            slots.__setitem__.assert_called_once_with((0, slice(0, 4)), req.output_ids[1:])
            next_req.output_ids.extend([mtp.FSQ_BASE] * 2)
            slots = draft(next_req)
            slots.__setitem__.assert_called_once_with((0, slice(0, 2)), req.output_ids[3:])
            empty = draft(SimpleNamespace(session_id="other", output_ids=[mtp.FSQ_BASE]))
            empty.__setitem__.assert_called_once_with((0, slice(0, 4)), [-1] * 4)
            load.assert_not_called()

    def test_dual_pass_fallback_and_layout(self):
        torch = SimpleNamespace(bfloat16=1, float8_e4m3fn=2, float32=3)
        x = SimpleNamespace(ndim=2, dtype=1, shape=(16, 4096), numel=lambda: 16 * 4096)
        weight = SimpleNamespace(ndim=2, dtype=2, shape=(4096, 64), t=lambda: "nk")
        scale = SimpleNamespace(dtype=3, numel=lambda: 64)
        module = SimpleNamespace(apply_fp8_linear=Mock(return_value="upstream"))
        with patch.dict(sys.modules, torch=torch), \
                patch("ora_ora.kernels.fp8_fp16acc_sm120.try_fp8_linear", side_effect=["hit", None]) as dual:
            self.assertTrue(install_sglang_fp8_hook(module, env={"ORA_OPT_KERNELS": "1", "ORA_FP8_DUAL_PASS": "1"},
                                                   is_capturing_fn=lambda: False))
            self.assertEqual(module.apply_fp8_linear(x, weight, scale), "hit")
            dual.assert_called_once_with(x, "nk", scale)
            self.assertEqual(module.apply_fp8_linear(x, weight, scale), "upstream")
            self.assertEqual(module.apply_fp8_linear(x, weight, scale, bias=1), "upstream")
            self.assertEqual(dual.call_count, 2)

    def test_norm_dispatch_and_fallback(self):
        dtype = object()
        torch = SimpleNamespace(bfloat16=dtype, cuda=SimpleNamespace(get_device_capability=lambda dev: (12, 0)))
        original = Mock()
        module = SimpleNamespace(gemma_fused_add_rmsnorm=original)
        with patch.dict(sys.modules, torch=torch), \
                patch("ora_ora.kernels.fused_norm_nvfp4_sm120.FusedNormQuantNVFP4SM120.gemma_bf16") as fused:
            install_norm(module)
            x = SimpleNamespace(is_cuda=True, ndim=2, shape=(8, 4096), dtype=dtype, device="cuda")
            module.gemma_fused_add_rmsnorm(x, 1, 2, 1e-6)
            fused.assert_called_once_with(x, 1, 2, 1e-6, out=(x, 1))
            x.is_cuda = False
            module.gemma_fused_add_rmsnorm(x, 1, 2, 1e-6)
            original.assert_called_once_with(x, 1, 2, 1e-6)

    def test_vision_installs_after_loading(self):
        class Vision:
            deepstack_visual_indexes = []

            def forward(self, x):
                return x

        with patch("ora_ora.kernels.vit_fp8_sm120.install_hybrid_fp8_vision") as install:
            install_vision(SimpleNamespace(Qwen3VLMoeVisionModel=Vision))
            install.assert_not_called()
            model = Vision()
            self.assertEqual(model.forward(9), 9)
            install.assert_called_once_with(model)

    def test_preview_ring_checksum(self):
        for profile, expected in (("ordinary", False), ("oh-my-gah", True)):
            with patch.dict(os.environ, ORA_GDN_VERIFY_CHECKSUM="1", ORA_PROFILE=profile):
                self.assertEqual(overlay_hooks._preview_checksum(), expected)

    def test_direct_episode_and_transfer(self):
        runner = Mock(turn=0)
        backend = direct_actor_server.DirectBackend(runner)
        context = SimpleNamespace(session_id="active", prompt="pick up")
        with patch.dict(sys.modules, serve=SimpleNamespace(canonical_groundings=str)):
            asyncio.run(backend.open_session(context))
        runner.reset_episode.assert_called_once()
        runner.export_gdn_pinned_shm.return_value = {"ok": True}
        msg = dict(type="export_gdn", sid="transfer", seq=1, episode_id="episode")
        self.assertFalse(backend.export_direct_gdn(msg, "wrong")["ok"])
        self.assertTrue(backend.export_direct_gdn(msg, "active")["ok"])
        runner.export_gdn_pinned_shm.assert_called_once_with("episode", "transfer", 1)
        asyncio.run(backend.close())
        self.assertIsNone(backend.context)

    def test_direct_camera_budget(self):
        from unittest.mock import AsyncMock

        runner = Mock()
        runner.policy.norm_stats.state = {"mean": [0] * 20}
        processor = runner.policy.adapter.processor.image_processor
        processor.merge_size = 2
        processor.get_number_of_image_patches.return_value = 1200
        serve = SimpleNamespace(DEFAULT_CAMERAS=["front=480x640"], CAMERAS=("front",), EMBODIMENT="robot")
        server = Mock(StreamingServerCfg=SimpleNamespace)
        factory = Mock()
        factory.return_value.run = AsyncMock()
        args = direct_actor_server.parse_args(["--checkpoint", "policy", "--profile", "oh-my-gah"])
        with patch.dict(sys.modules, {"serve": serve, "ora.inference.streaming.server": server}), \
                patch.object(direct_actor_server, "wrap_streaming_server_cls", return_value=factory):
            asyncio.run(direct_actor_server.serve_actor(runner, args))
        cfg = factory.call_args.args[1]
        self.assertEqual(cfg.max_image_tokens, 4096)
        self.assertEqual(factory.call_args.kwargs["image_tokens"](cfg.camera_shapes[0]), 300)
        processor.get_number_of_image_patches.assert_called_once_with(480, 640, {})
