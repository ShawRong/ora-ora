# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for v0.4 core integrations: vit_w16a16_sm120, M=4 verify, post-response LazySuffix."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ora_ora.serving import direct_actor_runtime as dar
from ora_ora.serving.direct_actor_server import DirectBackend


class TestV04CoreIntegrations(unittest.TestCase):
    def test_01_vit_w16a16_packaged_cu_and_zero_gpu_import(self) -> None:
        cu_path = Path(__file__).resolve().parents[1] / "ora_ora" / "kernels" / "vit_w16a16_sm120.cu"
        self.assertTrue(cu_path.is_file(), f"Missing {cu_path}")
        code = (
            "import sys; "
            "from ora_ora.kernels import VitW16A16SM120Engine, vit_h16816_gemm, "
            "vit_fa_d72_fp16, vit_fused_qk_rope_inplace, vit_fused_add_ln_d1152; "
            "assert 'torch' not in sys.modules; "
            "assert 'sglang' not in sys.modules; "
            "print('OK')"
        )
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(p.stdout.strip(), "OK")

    def test_02_vit_w16a16_cpu_fail_closed_and_splitk_guard(self) -> None:
        from ora_ora.kernels import (
            VitW16A16SM120Engine,
            vit_fa_d72_fp16,
            vit_fused_add_ln_d1152,
            vit_fused_qk_rope_inplace,
            vit_h16816_gemm,
        )

        cpu = SimpleNamespace(is_cuda=False)
        for fn in (
            lambda: vit_h16816_gemm(cpu, cpu),
            lambda: vit_fa_d72_fp16(cpu, cpu, 16, 0.1),
            lambda: vit_fused_qk_rope_inplace(cpu, cpu, cpu),
            lambda: vit_fused_add_ln_d1152(cpu, None, None, cpu, cpu),
        ):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                fn()

        # VIT16-BUG-01 hardening: split_k > 3 must raise ValueError
        with self.assertRaisesRegex(ValueError, "split_k"):
            vit_fused_add_ln_d1152(cpu, cpu, None, cpu, cpu, split_k=4)

        with self.assertRaisesRegex(ValueError, "Unsupported mode"):
            VitW16A16SM120Engine(None, [], mode="bad_mode")

    def test_03_direct_actor_config_v04_defaults(self) -> None:
        cfg = dar.DirectActorConfig("policy")
        self.assertTrue(cfg.strict_bf16_vit)
        self.assertTrue(cfg.vit_w16a16)
        self.assertEqual(cfg.verify_width, 4)
        self.assertTrue(cfg.post_response_suffix)
        env = cfg.environment()
        self.assertEqual(env["ORA_VIT_FP8"], "0")
        self.assertEqual(env["ORA_VIT_W16A16"], "1")
        with self.assertRaisesRegex(ValueError, "verify_width"):
            dar.DirectActorConfig("policy", verify_width=3)

    def test_04_m4_fixed_action_outcomes_always_defer_width3_suffix(self) -> None:
        runner = dar.DirectActorRunner.__new__(dar.DirectActorRunner)
        runner._closed = False
        runner._torch = SimpleNamespace(inference_mode=nullcontext)
        runner.verifier = dar.TemporalRepeatVerifier()
        runner.suffix = dar.LazySuffixCache()
        runner.fsq_decoder = Mock()
        runner.physical_tokens = 100
        runner.turn = 1

        graph = dar._FixedAction.__new__(dar._FixedAction)
        graph.verify_width = 4
        graph.lib = Mock()
        graph.lib.run.return_value = 0
        graph.handle = 1
        graph.block = SimpleNamespace(key=(1017, 42))
        graph.stream = Mock()
        graph.host = Mock()
        graph.draft = Mock()
        graph.count = Mock()
        graph.camera = SimpleNamespace(tokens=range(917))

        for count in range(5):
            with self.subTest(count=count):
                graph.count.item.return_value = count
                res = graph.run(runner, 0)
                self.assertEqual(res.verified_steps, count)
                self.assertEqual(res.decode_graph_steps, 4 - count)
                self.assertEqual(runner.suffix.pending, (1017 + 4, 42 + 4, 3))
                runner._replay_suffix = Mock()
                runner.flush_suffix()
                self.assertIsNone(runner.suffix.pending)

        graph.count.item.return_value = 5
        with self.assertRaisesRegex(RuntimeError, "Invalid conditional action prefix"):
            graph.run(runner, 0)

    def test_05_post_response_suffix_in_runner_and_server_no_duplicate_flush(self) -> None:
        events: list[str] = []
        runner = dar.DirectActorRunner.__new__(dar.DirectActorRunner)
        runner._closed = False
        runner.config = dar.DirectActorConfig("policy", post_response_suffix=True)
        runner._torch = SimpleNamespace(inference_mode=nullcontext)
        runner.suffix = dar.LazySuffixCache()
        runner.physical_tokens = 100

        def fake_step(*args, **kwargs):
            events.append("step")
            runner.suffix.defer(1021, 46, include_last=True)
            return dar.DirectStepResult([1, 2, 3, 4, 5], [], 50.0, True, 0, 4)

        def fake_replay(base, pos, width):
            events.append(f"replay:{width}")

        runner.step_action_jpegs = fake_step
        runner._replay_suffix = fake_replay

        runner.step_and_publish([], None, publish=lambda _r: events.append("publish"))
        # Boundary flush after post-response must be an idempotent no-op!
        runner.flush_suffix()
        self.assertEqual(events, ["step", "publish", "replay:3"])
        self.assertEqual(runner.diagnostics()["post_response_suffix_flushes"], 1)

        # DirectBackend.infer also flushes suffix AFTER yielding BackendActionResult
        events.clear()
        runner.turn = 1
        runner.resident_tokens = 0
        backend = DirectBackend(runner)
        backend.context = SimpleNamespace(session_id="s0", debug_fields=False)
        backend.prompt = "pick up"
        obs = SimpleNamespace(action_temperature=0, temperature=0)

        class _FakeRoute:
            ACTION = "action"

        fake_backend_mod = SimpleNamespace(
            BackendActionResult=lambda **kw: events.append("yield_action") or ("action", kw),
            BackendDebugEvent=lambda **kw: ("debug", kw),
            BackendRouteEvent=lambda **kw: ("route", kw),
            Route=_FakeRoute,
        )

        async def _collect():
            return [ev async for ev in backend.infer(obs)]

        with patch.dict(sys.modules, {"ora.inference.streaming.backend": fake_backend_mod}):
            asyncio.run(_collect())

        self.assertEqual(events, ["step", "yield_action", "replay:3"])
        self.assertIsNone(runner.suffix.pending)

    def test_06_w8a16_prefill_and_gdn_sm120_zero_gpu_import_and_cpu_fail_closed(self) -> None:
        kdir = Path(__file__).resolve().parents[1] / "ora_ora" / "kernels"
        self.assertTrue((kdir / "w8a16_prefill_sm120.cu").is_file())
        self.assertTrue((kdir / "gdn_sm120.cu").is_file())
        code = (
            "import sys; "
            "from ora_ora.kernels import w8a16_prefill_linear_sm120, preallocate_w8a16_prefill_buffers, "
            "gdn_decode_sm120, gdn_prefill_sm120, preallocate_gdn_sm120; "
            "assert 'torch' not in sys.modules; "
            "assert 'triton' not in sys.modules; "
            "print('OK')"
        )
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(p.stdout.strip(), "OK")

        from ora_ora.kernels import gdn_decode_sm120, gdn_prefill_sm120, w8a16_prefill_linear_sm120

        cpu = SimpleNamespace(is_cuda=False)
        for fn in (
            lambda: w8a16_prefill_linear_sm120(cpu, cpu, cpu),
            lambda: gdn_decode_sm120(cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu),
            lambda: gdn_prefill_sm120(cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu),
        ):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                fn()

    def test_07_anti_stall_config_and_server_defaults(self) -> None:
        # Raw DirectActorConfig defaults keep bit-exact deterministic greedy replay untouched.
        cfg = dar.DirectActorConfig("policy")
        self.assertFalse(cfg.prevent_repeats)
        self.assertFalse(cfg.adaptive_action_temperature)
        self.assertEqual(cfg.base_action_temperature, 0.0)
        with self.assertRaisesRegex(ValueError, "base_action_temperature"):
            dar.DirectActorConfig("policy", base_action_temperature=-0.1)
        with self.assertRaisesRegex(ValueError, "base_action_temperature"):
            dar.DirectActorConfig("policy", base_action_temperature=2.5)

        # DirectBackend advertises action_temperature_max=0.0 for greedy config and 1.0 for adaptive config.
        greedy_runner = SimpleNamespace(config=cfg)
        self.assertEqual(DirectBackend(greedy_runner).action_temperature_max, 0.0)
        live_cfg = dar.DirectActorConfig(
            "policy", prevent_repeats=True, adaptive_action_temperature=True, base_action_temperature=0.05
        )
        self.assertEqual(DirectBackend(SimpleNamespace(config=live_cfg)).action_temperature_max, 1.0)

        # Live direct_actor_server.main() defaults match upstream serve.py anti-stall settings.
        from ora_ora.serving import direct_actor_server as das

        captured = {}

        class _FakeRunner:
            def __init__(self, config):
                captured["config"] = config

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        async def _noop_serve(runner, args):
            return None

        clean_env = {
            k: v
            for k, v in __import__("os").environ.items()
            if k not in ("ORA_PREVENT_REPEATS", "ORA_ADAPTIVE_ACTION_TEMP", "ORA_ACTION_TEMPERATURE")
        }
        with (
            patch.dict("os.environ", clean_env, clear=True),
            patch.object(das, "parse_args", return_value=SimpleNamespace(
                checkpoint="policy", profile="oh-my-gah", mem_fraction=0.72,
                max_context_tokens=8192, max_text_tokens=2048,
            )),
            patch.object(das, "serve_actor", side_effect=_noop_serve),
        ):
            das.main(_FakeRunner, dar.DirectActorConfig)
        self.assertTrue(captured["config"].prevent_repeats)
        self.assertTrue(captured["config"].adaptive_action_temperature)
        self.assertAlmostEqual(captured["config"].base_action_temperature, 0.05)

    def test_08_pick_slot_in_graph_repeat_masking_and_adaptive_temp(self) -> None:
        import math

        class _T:
            """Minimal CPU array shim matching the PyTorch tensor subset used by _pick_slot."""

            def __init__(self, data):
                self._d = list(data) if isinstance(data, (list, tuple)) else [data]
                self._scalar = not isinstance(data, (list, tuple))

            def __len__(self):
                return len(self._d)

            def __getitem__(self, idx):
                if isinstance(idx, slice):
                    return _T(self._d[idx])
                return _T(self._d[idx])

            def __setitem__(self, idx, val):
                v = val._d[0] if isinstance(val, _T) else val
                self._d[idx] = v

            def index_select(self, dim, index):
                return _T([self._d[int(i)] for i in index._d])

            def float(self):
                return _T([float(x) for x in self._d])

            def long(self):
                return _T(int(self._d[0])) if self._scalar else _T([int(x) for x in self._d])

            def argmax(self):
                best_i = max(range(len(self._d)), key=lambda i: self._d[i])
                return _T(best_i)

            def reshape(self, *shape):
                return _T(list(self._d))

            def all(self):
                return _T(all(bool(x) for x in self._d))

            def __eq__(self, other):
                if isinstance(other, _T):
                    if other._scalar and not self._scalar:
                        return _T([x == other._d[0] for x in self._d])
                    if self._scalar and other._scalar:
                        return _T(self._d[0] == other._d[0])
                    return _T([a == b for a, b in zip(self._d, other._d)])
                return _T(self._d[0] == other) if self._scalar else _T([x == other for x in self._d])

            def __and__(self, other):
                a = self._d[0] if self._scalar else self._d
                b = other._d[0] if other._scalar else other._d
                if isinstance(a, list) and not isinstance(b, list):
                    return _T([bool(x) and bool(b) for x in a])
                if not isinstance(a, list) and isinstance(b, list):
                    return _T([bool(a) and bool(x) for x in b])
                if isinstance(a, list):
                    return _T([bool(x) and bool(y) for x, y in zip(a, b)])
                return _T(bool(a) and bool(b))

            def __or__(self, other):
                return _T(int(self._d[0]) | int(other._d[0]))

            def __mul__(self, other):
                b = other._d[0]
                return _T([x * b for x in self._d])

            def __add__(self, other):
                return _T([a + b for a, b in zip(self._d, other._d)])

        fake_torch = SimpleNamespace(
            inf=math.inf,
            full_like=lambda t, v: _T([v] * len(t)),
            where=lambda cond, x, y: _T([a if c else b for c, a, b in zip(cond._d, x._d, y._d)]),
        )

        allowed = _T([10, 11, 12])
        logits = _T([0.0] * 15)
        logits._d[10] = 5.0
        logits._d[11] = 3.0
        logits._d[12] = 1.0

        # 1. Bit-exact greedy bypass when _anti_stall_enabled=False
        runner = dar.DirectActorRunner.__new__(dar.DirectActorRunner)
        runner._anti_stall_enabled = False
        self.assertEqual(dar._pick_slot(logits, allowed, 4, runner)._d, [10])

        # 2. Guard active at slot 4 with matching prefix masks previous token (10 -> 11) and sets guard_fired=1
        runner.config = dar.DirectActorConfig(
            "policy", prevent_repeats=True, adaptive_action_temperature=True, base_action_temperature=0.05
        )
        runner._torch = fake_torch
        runner._anti_stall_enabled = True
        runner.tokens = _T([1, 2, 3, 4, 0])
        runner._guard_prev = _T([1, 2, 3, 4, 10])
        runner._guard_slot = _T([4])
        runner._guard_fired = _T([0])
        runner._guard_temp = _T([0.0])
        runner._guard_gumbel = [_T([0.0, 0.0, 0.0]) for _ in range(5)]
        runner._repeat_slot = 4
        runner._prev_action = [1, 2, 3, 4, 10]
        runner._next_temp = 0.05

        picked = dar._pick_slot(logits, allowed, 4, runner)
        self.assertEqual(picked._d, [11])
        self.assertEqual(runner._guard_fired._d[0], 1)

        # 3. Prefix mismatch does NOT fire guard (returns top token 10, fired=0)
        runner.tokens = _T([1, 2, 9, 4, 0])
        runner._guard_fired = _T([0])
        picked2 = dar._pick_slot(logits, allowed, 4, runner)
        self.assertEqual(picked2._d, [10])
        self.assertEqual(runner._guard_fired._d[0], 0)

        # 4. Guard at slot 0 masks prev[0] unconditionally when guard_slot == 0
        runner._guard_slot = _T([0])
        runner._guard_prev = _T([10, 2, 3, 4, 5])
        runner._guard_fired = _T([0])
        picked0 = dar._pick_slot(logits, allowed, 0, runner)
        self.assertEqual(picked0._d, [11])
        self.assertEqual(runner._guard_fired._d[0], 1)

        # 5. Gumbel-max perturbation applies to slots > 0 when temp > 0 (shifts choice 10 -> 12)
        runner._guard_slot = _T([-1])
        runner._guard_fired = _T([0])
        runner._guard_temp = _T([1.0])
        runner._guard_gumbel[2] = _T([0.0, 0.0, 10.0])
        picked_g = dar._pick_slot(logits, allowed, 2, runner)
        self.assertEqual(picked_g._d, [12])

        # 6. _update_anti_stall decrements repeat_slot and ramps temp on fire, then recovers cleanly
        runner._repeat_slot = 4
        runner._next_temp = 0.05
        runner._update_anti_stall([1, 2, 3, 4, 11], fired=True)
        self.assertEqual(runner._repeat_slot, 3)
        self.assertAlmostEqual(runner._next_temp, 0.15)
        self.assertEqual(runner.diagnostics()["anti_stall_guard_fires"], 1)
        runner._update_anti_stall([1, 2, 3, 9, 11], fired=False)
        self.assertEqual(runner._repeat_slot, 4)
        self.assertAlmostEqual(runner._next_temp, 0.05)

        # 7. _FixedAction.run resets draft[0] = -1 (NEVER draft[1..3]!) when repeat_slot < verify_width
        runner._closed = False
        runner.verifier = dar.TemporalRepeatVerifier()
        runner.verifier.previous = _T([1, 2, 3, 4, 10])
        runner.suffix = dar.LazySuffixCache()
        runner.fsq_decoder = Mock()
        runner.physical_tokens = 100
        runner.turn = 1
        runner._repeat_slot = 3
        runner._prev_action = [1, 2, 3, 4, 10]
        runner._prepare_anti_stall = Mock()

        draft_buf = [1, 2, 3, 4, 10]

        class _DraftShim:
            def copy_(self, src):
                draft_buf[:] = list(src._d)

            def __setitem__(self, idx, val):
                draft_buf[idx] = val

        graph = dar._FixedAction.__new__(dar._FixedAction)
        graph.verify_width = 4
        graph.lib = Mock()
        graph.lib.run.return_value = 0
        graph.handle = 1
        graph.block = SimpleNamespace(key=(1017, 42))
        graph.stream = Mock()
        graph.host = Mock()
        graph.host.tolist.return_value = [1, 2, 3, 9, 11]
        graph.draft = _DraftShim()
        graph.count = Mock()
        graph.count.item.return_value = 0
        graph.guard_fired_host = Mock()
        graph.guard_fired_host.item.return_value = 1
        graph.camera = SimpleNamespace(tokens=range(917))

        graph.run(runner, 0)
        self.assertEqual(draft_buf[0], -1)
        self.assertEqual(draft_buf[1:], [2, 3, 4, 10])
        self.assertEqual(runner._repeat_slot, 2)

    def test_09_v040_release_version_strict_w8a16_default_and_hetero_direct_actor(self) -> None:
        import io
        import json
        import tempfile
        from ora_ora import __version__
        from ora_ora.cli import main as cli_main
        from ora_ora.config import load_deployment_config
        from ora_ora import kernels

        self.assertEqual(__version__, "0.5.0")
        # All 9 SM120 kernel entry points are exported cleanly from ora_ora.kernels
        for sym in (
            "w4a4_decode_mm_fp4_sm120",
            "w4a4_prefill_sm120",
            "w8a16_decode_sm120",
            "w8a16_prefill_linear_sm120",
            "w8a8_prefill_linear_fp16acc",
            "VitW16A16SM120Engine",
            "gdn_decode_sm120",
            "fused_silu_mul_nvfp4_quant_sm120",
            "attn_sm120_forward",
        ):
            self.assertIn(sym, kernels.__all__)

        repo_root = Path(__file__).resolve().parents[1]
        configs_dir = repo_root / "configs"

        # Flagship pair_2gpu_oh_my_gah_nvfp4 defaults to strict W8A16 (ORA_MIXED_PREFILL_W8A8=0)
        cfg = load_deployment_config(configs_dir / "pair_2gpu_oh_my_gah_nvfp4.yaml")
        self.assertFalse(cfg.actor.mixed_prefill_w8a8)
        plan_default = cfg.build_launch_plan(runtime_profile="oh-my-gah")
        self.assertEqual(plan_default["actor"]["env"]["ORA_MIXED_PREFILL_W8A8"], "0")
        self.assertEqual(plan_default["actor"]["runner_mode"], "direct_actor")

        # YAML mixed_prefill_w8a8: true works as explicit opt-in under oh-my-gah, never under ordinary
        with tempfile.TemporaryDirectory() as td:
            y = Path(td) / "optin.yaml"
            y.write_text("actor:\n  mixed_prefill_w8a8: true\n", encoding="utf-8")
            for profile, expected in (("ordinary", "0"), ("oh-my-gah", "1")):
                buf = io.StringIO()
                with patch("sys.stdout", buf), patch("sys.stderr", io.StringIO()):
                    rc = cli_main(["serve", "--profile", profile, "--config", str(y), "--dry-run"])
                self.assertEqual(rc, 0)
                self.assertEqual(json.loads(buf.getvalue())["actor"]["env"]["ORA_MIXED_PREFILL_W8A8"], expected)

        # Hetero-precision pair_2gpu_mixed_nvfp4_fp8 supports DirectActor NVFP4 + FP8 Thinker
        buf = io.StringIO()
        with patch("sys.stdout", buf), patch("sys.stderr", io.StringIO()):
            rc = cli_main([
                "serve", "--profile", "oh-my-gah",
                "--config", str(configs_dir / "pair_2gpu_mixed_nvfp4_fp8.yaml"),
                "--actor-runner", "direct_actor", "--dry-run",
            ])
        self.assertEqual(rc, 0)
        mixed_plan = json.loads(buf.getvalue())
        self.assertEqual(mixed_plan["actor"]["runner_mode"], "direct_actor")
        self.assertEqual(mixed_plan["actor"]["precision"], "nvfp4")
        self.assertEqual(mixed_plan["actor"]["env"]["ORA_MIXED_PREFILL_W8A8"], "0")
        self.assertEqual(mixed_plan["thinker"]["precision"], "fp8")


if __name__ == "__main__":
    unittest.main()
