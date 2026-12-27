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


if __name__ == "__main__":
    unittest.main()
