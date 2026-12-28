"""CPU-only unit tests for `ora-ora install-overlay`, `overlay_hooks`, and hardened `serve` helpers."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import socket
import tempfile
import types
import unittest
from unittest.mock import patch

from ora_ora.cli import main as cli_main, wait_port
from ora_ora.serving import install_overlay, overlay_hooks

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with patch("sys.stdout", buf):
        rc = cli_main(argv)
    return rc, buf.getvalue()


_MOCK_UPSTREAM_SERVE_PY = '''"""Minimal mock of upstream amazon-far/Ora serving/sglang/serve.py with exact anchor lines."""
import argparse
import asyncio
import os
import time
import torch

class Policy:
    def _build(self):
        class HostLayoutEncoder:
            def _finalize_prepared(self, *, input_ids_cpu, mm_token_type_ids, pixel_values, image_grid_thw_cpu):
                mean, std = self._adapter._image_stats
                pixels = None if not image_grid_thw_cpu.numel() else normalize_uint8_pixels(
                    pixel_values.to(self._device, non_blocking=True), torch.bfloat16, mean, std)
                return pixels

class FastProtocolProcessor:
    def __call__(self, logits, custom_param_list):
        for i, params in enumerate(custom_param_list):
            out = []
            force = params.get("force")
            if not out:
                row, t, k = 0, 1.0, 1  # route token: greedy over the allowed first tokens (TRT runner rule)

class EngineSession:
    def __init__(self):
        self.resident_tokens = self.next_position = self.turn = 0
        self.custom_params = {}
        self.session_id = "s0"

    async def generate(self, prepared, sampling_rule, *, force: int | None = None, chat: bool = False,
                       guard: list[int] | None = None, prefill: bool = False, base: int | None = None,
                       evict: bool = False) -> tuple[str, list[int], bool]:
        sampling = {"max_new_tokens": 1,
                    "stop_token_ids_only": True, "custom_params": {**self.custom_params, "sampling": sampling_rule,
                                                                   "force": force, "chat": chat, "guard": guard}}  # fmt: skip
        return ("action", [], False)

class SglangSession:
    def __init__(self, backend, context):
        self.backend, self.context = backend, context
        self.turns = 0
        self.opened = False
        self.next_temperature = self.last_base_temperature = None  # adaptive action temperature

    async def infer(self, observation):
        b, p = self.backend, self.backend.policy
        model_obs = observation
        prepared = await asyncio.to_thread(p.prepare_gpu, model_obs, self.prompt if self.turns == 0 else None)
        t1 = time.perf_counter()
        rule = self._rule(observation)
        base_t = rule[2]
        if b.adaptive_action_temperature and self.last_base_temperature == base_t:
            rule[2] = self.next_temperature
        guard = [self.repeat_slot, *self.prev_action] if b.prevent_repeats and self.prev_action is not None else None
        force = p.protocol.think_token_id if self.turns == 0 and b.force_opening_reasoning else None
        kind, ids, fired = await self.session.generate(prepared, rule, force=force, guard=guard)
        return kind, ids, fired

    async def prefill_assistant(self, prefill):
        p = self.backend.policy
        turn = None
        kind, _, _ = await self.session.generate(turn, self._rule(prefill.observation),
                                                 force=p.protocol.think_token_id, prefill=True)  # fmt: skip
        return kind

    async def close(self) -> None:
        if self.opened:
            self.opened = False

class SglangBackend:
    def __init__(self, engine, policy: Policy, session_cfg, default_sampling, *, prevent_repeats: bool = True,
                 adaptive_action_temperature: bool = True, force_opening_reasoning: bool = True) -> None:  # fmt: skip
        self.engine, self.policy, self.session_cfg = engine, policy, session_cfg
        self.default_sampling = list(default_sampling)
        self.prevent_repeats, self.adaptive_action_temperature = prevent_repeats, adaptive_action_temperature
        self.force_opening_reasoning = force_opening_reasoning
        self.action_temperature_max = 1.0 if adaptive_action_temperature else None
        self.fsq = FsqDecodePool(policy.checkpoint)
        warm = [slot[0] for slot in policy.protocol.action_schedule]
        reference = policy.decoder.decode(warm)
        for f in [self.fsq.pool.submit(_fsq_worker_decode, warm) for _ in range(4)]:  # start + check both workers
            if np.abs(f.result() - reference).max() > 1e-5:
                raise RuntimeError("CPU FSQ decode disagrees with the CUDA decoder")
        self.processor = FastProtocolProcessor.to_str()

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-opening-reasoning", action=argparse.BooleanOptionalAction, default=True,
                    help="the episode's first turn is a reasoning turn (TRT streaming contract)")
    args = ap.parse_args()
    from ora.inference.streaming.server import StreamingInferenceServer, StreamingServerCfg
    settings = {}
    settings["mm_feature_transport"] = "cuda_ipc"  # GPU pixels go to the scheduler by CUDA IPC, not pickle
    backend = SglangBackend(engine, policy, session_cfg, (float(s[0]), int(s[1]), float(s[2]), int(s[3])),
                            prevent_repeats=args.prevent_repeated_action_turns,
                            adaptive_action_temperature=args.adaptive_action_temperature,
                            force_opening_reasoning=args.force_opening_reasoning)  # fmt: skip
    image_processor = policy.adapter.processor.image_processor

    def image_tokens(shape) -> int:  # model tokens of one camera image (processor resize grid, merged)
        return image_processor.get_number_of_image_patches(shape[0], shape[1], {}) // image_processor.merge_size**2

    server = StreamingInferenceServer(
        backend,
        StreamingServerCfg(),
    )
    return 0
'''

_MOCK_UPSTREAM_SITECUSTOMIZE_PY = '''"""Mock upstream Ora sitecustomize.py."""
_UPSTREAM_LOADED = True
'''


def _create_mock_ora_tree(base: Path) -> Path:
    ora_root = base / "Ora"
    serve_py = ora_root / "serving" / "sglang" / "serve.py"
    sc_py = ora_root / "serving" / "sglang" / "overlay" / "sitecustomize.py"
    serve_py.parent.mkdir(parents=True, exist_ok=True)
    sc_py.parent.mkdir(parents=True, exist_ok=True)
    serve_py.write_text(_MOCK_UPSTREAM_SERVE_PY, encoding="utf-8")
    sc_py.write_text(_MOCK_UPSTREAM_SITECUSTOMIZE_PY, encoding="utf-8")
    return ora_root


class TestOverlayInstallerAndHooks(unittest.TestCase):
    def test_01_install_check_doctor_idempotent_and_uninstall_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ora_root = _create_mock_ora_tree(base)
            model_dir = base / "models"
            (model_dir / "policy-nvfp4").mkdir(parents=True)
            (model_dir / "dflash2-nvfp4").mkdir(parents=True)

            serve_py = ora_root / "serving" / "sglang" / "serve.py"
            sc_py = ora_root / "serving" / "sglang" / "overlay" / "sitecustomize.py"
            orig_serve = serve_py.read_bytes()
            orig_sc = sc_py.read_bytes()

            # 1. Before install: --check exits 1, doctor --config fails closed
            rc_chk0, out_chk0 = _run_cli(["install-overlay", "--ora-root", str(ora_root), "--check"])
            self.assertEqual(rc_chk0, 1)
            self.assertFalse(json.loads(out_chk0)["installed"])

            with patch.dict(os.environ, {"ORA_MODEL_DIR": str(model_dir)}):
                rc_doc0, out_doc0 = _run_cli(
                    ["doctor", "--config", str(CONFIGS_DIR / "pair_2gpu_nvfp4.yaml"), "--ora-root", str(ora_root)]
                )
            self.assertEqual(rc_doc0, 1)
            self.assertFalse(json.loads(out_doc0)["ready"])

            # 2. Install overlay -> exits 0, backups created, compiles cleanly
            rc_inst1, out_inst1 = _run_cli(["install-overlay", "--ora-root", str(ora_root)])
            self.assertEqual(rc_inst1, 0, msg=out_inst1)
            st1 = json.loads(out_inst1)
            self.assertTrue(st1["installed"])
            self.assertTrue(st1["backups_present"])
            self.assertTrue((serve_py.parent / "serve.py.bak_pre_ora_ora").is_file())
            self.assertTrue((sc_py.parent / "sitecustomize.py.bak_pre_ora_ora").is_file())

            # 3. --check exits 0 and doctor --config passes!
            rc_chk1, out_chk1 = _run_cli(["install-overlay", "--ora-root", str(ora_root), "--check"])
            self.assertEqual(rc_chk1, 0)
            self.assertTrue(json.loads(out_chk1)["installed"])

            with patch.dict(os.environ, {"ORA_MODEL_DIR": str(model_dir)}):
                rc_doc1, out_doc1 = _run_cli(
                    ["doctor", "--config", str(CONFIGS_DIR / "pair_2gpu_nvfp4.yaml"), "--ora-root", str(ora_root)]
                )
            self.assertEqual(rc_doc1, 0, msg=out_doc1)
            doc1 = json.loads(out_doc1)
            self.assertTrue(doc1["ready"])
            self.assertTrue(doc1["serving_runtime"]["overlay_installed"])
            self.assertTrue(doc1["serving_runtime"]["supports_role_split_flags"])

            # 4. Idempotent second install: byte-identical files and backups untouched
            patched_serve_bytes = serve_py.read_bytes()
            patched_sc_bytes = sc_py.read_bytes()
            rc_inst2, out_inst2 = _run_cli(["install-overlay", "--ora-root", str(ora_root)])
            self.assertEqual(rc_inst2, 0)
            self.assertIn("idempotent", json.loads(out_inst2)["details"][0].lower())
            self.assertEqual(serve_py.read_bytes(), patched_serve_bytes)
            self.assertEqual(sc_py.read_bytes(), patched_sc_bytes)
            self.assertEqual((serve_py.parent / "serve.py.bak_pre_ora_ora").read_bytes(), orig_serve)

            # 5. --uninstall restores original upstream files byte-for-byte and removes backups
            rc_un, out_un = _run_cli(["install-overlay", "--ora-root", str(ora_root), "--uninstall"])
            self.assertEqual(rc_un, 0, msg=out_un)
            self.assertFalse(json.loads(out_un)["installed"])
            self.assertEqual(serve_py.read_bytes(), orig_serve)
            self.assertEqual(sc_py.read_bytes(), orig_sc)
            self.assertFalse((serve_py.parent / "serve.py.bak_pre_ora_ora").exists())
            self.assertFalse((sc_py.parent / "sitecustomize.py.bak_pre_ora_ora").exists())

            # 6. Post-uninstall --check exits 1
            rc_chk2, _ = _run_cli(["install-overlay", "--ora-root", str(ora_root), "--check"])
            self.assertEqual(rc_chk2, 1)

    def test_02_install_fails_closed_on_mismatched_upstream_anchors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ora_root = Path(td) / "Ora"
            serve_py = ora_root / "serving" / "sglang" / "serve.py"
            sc_py = ora_root / "serving" / "sglang" / "overlay" / "sitecustomize.py"
            serve_py.parent.mkdir(parents=True, exist_ok=True)
            sc_py.parent.mkdir(parents=True, exist_ok=True)
            serve_py.write_text("# incompatible serve.py\n", encoding="utf-8")
            sc_py.write_text("# upstream sitecustomize\n", encoding="utf-8")

            st = install_overlay(ora_root)
            self.assertFalse(st.installed)
            self.assertGreater(len(st.errors), 0)
            self.assertEqual(serve_py.read_text(encoding="utf-8"), "# incompatible serve.py\n")
            self.assertFalse((serve_py.parent / "serve.py.bak_pre_ora_ora").exists())

    def test_03_overlay_hooks_cpu_contracts_and_cli_env_flags(self) -> None:
        # 1. Retained recurrent state helper works on CPU without torch
        ret = types.SimpleNamespace(retained_recurrent_state=None, extend_prefix_lens=None)
        r0 = types.SimpleNamespace(_omni_gdn_imported=False)
        r1 = types.SimpleNamespace(_omni_gdn_imported=True)
        overlay_hooks.apply_retained_recurrent_state_for_imported(ret, [r0, r1])
        self.assertEqual(list(ret.retained_recurrent_state), [False, True])

        # 2. export_gdn_from_slot with gdn_mode='off' returns ok=True cleanly
        res_off = overlay_hooks.export_gdn_from_slot(None, None, sid="s1", seq=3, gdn_mode="off")
        self.assertTrue(res_off["ok"])
        self.assertEqual(res_off["gdn_mode"], "off")

        # 3. dflash_gpu_chain whitelist patch adds serve metadata keys when env flag set
        fake_chain = types.SimpleNamespace(_KNOWN={"one_model_protocol", "sampling", "__req__"})
        with patch.dict(os.environ, {"ORA_DFLASH_CHAIN_WHITELIST": "1"}):
            overlay_hooks._patch_dflash_gpu_chain_module(fake_chain)
        self.assertIn("disable_think", fake_chain._KNOWN)
        self.assertIn("gdn_sync_sid", fake_chain._KNOWN)
        self.assertIn("preserve_gdn", fake_chain._KNOWN)

        # 4. Launch plan wires ORA_FAST_HOST_PIPE=1, ORA_VISION_GRAPH_FA4=1, and flashinfer
        rc_def, out_def = _run_cli(["serve", "--config", str(CONFIGS_DIR / "pair_2gpu_nvfp4.yaml"), "--dry-run"])
        self.assertEqual(rc_def, 0)
        plan_def = json.loads(out_def)
        self.assertEqual(plan_def["actor"]["env"]["ORA_FAST_HOST_PIPE"], "1")
        self.assertEqual(plan_def["actor"]["env"]["ORA_VISION_GRAPH_FA4"], "1")
        self.assertEqual(plan_def["actor"]["env"]["OMNI_ATTENTION_BACKEND"], "flashinfer")
        self.assertIn("overlay", plan_def["actor"]["env"]["PYTHONPATH"])

        # 5. Serving module CPU import contract & mtp_action_drafter
        from ora_ora.serving import inspect_serving_runtime, mtp_action_drafter as mtp, vision_graph_sm120
        import ast
        from importlib import import_module
        from importlib.util import resolve_name

        serving_dir = REPO_ROOT / "ora_ora" / "serving"
        gpu_modules = {"fsq_gpu_decode", "gdn_transport_ring"}
        for source in serving_dir.glob("*.py"):
            for node in ast.walk(ast.parse(source.read_text(), filename=str(source))):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("ora_ora."):
                            import_module(alias.name)
                if not isinstance(node, ast.ImportFrom):
                    continue
                name = resolve_name("." * node.level + (node.module or ""), "ora_ora.serving")
                if name.split(".")[0] != "ora_ora":
                    continue
                for alias in node.names:
                    target = name.rsplit(".", 1)[-1]
                    if target in gpu_modules:
                        tree = ast.parse((serving_dir / f"{target}.py").read_text())
                        self.assertIn(alias.name, {getattr(n, "name", None) for n in tree.body})
                    elif name == "ora_ora.serving" and alias.name in gpu_modules:
                        self.assertTrue((serving_dir / f"{alias.name}.py").is_file())
                    else:
                        self.assertTrue(hasattr(import_module(name), alias.name))

        self.assertFalse(vision_graph_sm120.enabled())
        rt = inspect_serving_runtime(ora_serve_script="/nonexistent/serve.py")
        self.assertTrue(rt.gdn_ring_overlay_available)
        self.assertTrue(rt.thinker_sm120_overlay_available)
        self.assertFalse(rt.ready)

        self.addCleanup(mtp.reset_session)
        self.assertTrue(mtp.is_temporal_repeat(" TEMPORAL_REPEAT "))
        self.assertFalse(mtp.is_temporal_repeat("learned.pt"))
        req = types.SimpleNamespace(rid="episode:3")
        self.assertEqual(mtp._resolve_session_id(req, 0), "episode")
        mtp._record_prev_fsq("episode", list(range(5)))
        self.assertEqual(mtp.repeat_slots("episode"), [mtp.FSQ_BASE + i for i in range(5)])
        mtp.reset_session("episode")
        self.assertEqual(mtp.repeat_slots("episode"), [-1] * 5)

        for mode, expected in (("auto", "pinned_shm"), ("pinned_shm", "pinned_shm"), ("ogdn1_file", "ogdn1_file")):
            with self.subTest(mode=mode), patch.dict(os.environ, {"ORA_GDN_TRANSPORT": mode}):
                self.assertEqual(overlay_hooks._get_gdn_transport_mode(), expected)

        for name in ("", "temporal_repeat"):
            original = lambda *a, **kw: None
            mod = types.SimpleNamespace(_forced_suffix=lambda *a, **kw: None, _skip_draft=original)
            with patch.dict(os.environ, ORA_MTP_DRAFTER_CKPT=name):
                overlay_hooks._patch_dflash_serving_patches_module(mod)
                self.assertEqual(mod._skip_draft is original, not name)

    def test_04_wait_port_tcp_readiness_and_timeout(self) -> None:
        # Bind an ephemeral local TCP listener and verify wait_port returns True immediately
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        try:
            self.assertTrue(wait_port("127.0.0.1", port, timeout_s=2.0, poll_interval_s=0.05))
        finally:
            srv.close()

        # Closed port times out cleanly
        self.assertFalse(wait_port("127.0.0.1", port, timeout_s=0.1, poll_interval_s=0.02))


if __name__ == "__main__":
    unittest.main()
