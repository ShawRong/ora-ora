"""CPU-only unit tests for v0.3.1 strict-WxAx SM120 kernels and DirectActor defaults."""

from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ora_ora.config import load_deployment_config
from ora_ora.kernels import (
    per_token_quant_fp8_fp16safe,
    prepare_w4a4_prefill_sm120,
    w4a4_decode_mm_fp4_sm120,
    w4a4_prefill_sm120,
    w8a16_decode_sm120,
    w8a16_dual_proj_sm120,
    w8a8_gemm_fp16acc_sm120,
    w8a8_prefill_linear_fp16acc,
)
from ora_ora.kernels.w4a4_decode_sm120 import _select_k_warps
from ora_ora.kernels.w4a4_prefill_sm120 import select_tail_mma_n
from ora_ora.kernels.w8a16_decode_sm120 import _select_config
from ora_ora.serving import direct_actor_runtime as dar

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNELS_DIR = REPO_ROOT / "ora_ora" / "kernels"
CONFIGS_DIR = REPO_ROOT / "configs"


class TestV031WxAxKernels(unittest.TestCase):
    def test_01_lazy_imports_and_cu_packaging(self) -> None:
        # All 3 kernel modules + bundled .cu sources exist and compile cleanly on CPU
        for name in (
            "w4a4_decode_sm120.py",
            "w4a4_prefill_sm120.py",
            "_w4a4_prefill_sm120_impl.py",
            "w8a16_decode_sm120.py",
            "w8a8_prefill_fp16acc_sm120.py",
        ):
            src = KERNELS_DIR / name
            self.assertTrue(src.is_file(), f"Missing kernel module: {name}")
            with tempfile.TemporaryDirectory() as td:
                py_compile.compile(str(src), cfile=str(Path(td) / f"{name}c"), doraise=True)
        self.assertTrue((KERNELS_DIR / "w4a4_decode_sm120.cu").is_file())
        self.assertTrue((KERNELS_DIR / "w8a8_prefill_fp16acc_sm120.cu").is_file())

        # Star-import must NOT eagerly import torch or CUDA frameworks
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                "-c",
                (
                    "import sys; from ora_ora.kernels import *; "
                    "assert 'w4a4_decode_mm_fp4_sm120' in globals(); "
                    "assert 'w8a16_decode_sm120' in globals(); "
                    "assert 'w8a8_prefill_linear_fp16acc' in globals(); "
                    "assert not set(sys.modules).intersection({'torch', 'triton', 'cutlass', 'sglang', 'cuda'})"
                ),
            ],
            cwd=REPO_ROOT,
            check=True,
        )

    def test_02_cpu_fail_closed_and_tile_selectors(self) -> None:
        cpu = SimpleNamespace(is_cuda=False)
        for fn in (
            lambda: w4a4_decode_mm_fp4_sm120(cpu, cpu, cpu, cpu, cpu),
            lambda: w4a4_prefill_sm120(cpu, cpu, cpu, cpu),
            lambda: w8a16_decode_sm120(cpu, cpu, cpu),
            lambda: w8a16_dual_proj_sm120(cpu, cpu, cpu, cpu, cpu),
            lambda: per_token_quant_fp8_fp16safe(cpu),
            lambda: w8a8_gemm_fp16acc_sm120(cpu, cpu, cpu, cpu),
            lambda: w8a8_prefill_linear_fp16acc(cpu, cpu, cpu),
        ):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                fn()

        # W4A4PRE-BUG-01 guard: swizzle_m <= 0 or non-int rejected before CUDA launch
        for bad_sw in (0, -4, True, 1.5):
            with self.assertRaises(ValueError):
                prepare_w4a4_prefill_sm120(swizzle_m=bad_sw)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                w4a4_prefill_sm120(cpu, cpu, cpu, cpu, swizzle_m=bad_sw)  # type: ignore[arg-type]

        # Verify SM120 tile heuristics for Ora MLP & Attn/GDN shapes
        self.assertEqual(select_tail_mma_n(928), 2)
        self.assertEqual(select_tail_mma_n(917), 2)
        self.assertEqual(select_tail_mma_n(1024), 8)
        self.assertEqual(_select_k_warps(24576, 4096), 1)
        self.assertEqual(_select_k_warps(4096, 12288), 6)
        self.assertEqual(_select_config(1, 64, 4096), (8, 1, 0, True))
        self.assertEqual(_select_config(1, 12288, 4096), (4, 1, 0, False))
        self.assertEqual(_select_config(5, 12288, 4096), (4, 2, 0, False))
        self.assertEqual(_select_config(5, 10240, 4096), (4, 2, 680, False))

    def test_03_pair_oh_my_gah_defaults_to_direct_actor(self) -> None:
        cfg = load_deployment_config(CONFIGS_DIR / "pair_2gpu_oh_my_gah_nvfp4.yaml")
        self.assertEqual(cfg.actor.runner_mode, "direct_actor")
        self.assertTrue(cfg.thinker.enabled)
        plan = cfg.build_launch_plan(runtime_profile="oh-my-gah")
        self.assertEqual(plan["actor"]["runner_mode"], "direct_actor")
        self.assertEqual(plan["actor"]["cmd"][1:3], ["-m", "ora_ora.serving.direct_actor_runtime"])
        self.assertEqual(plan["actor"]["env"]["ORA_MIXED_PREFILL_W8A8"], "0")
        plan_w8a8 = cfg.build_launch_plan(runtime_profile="oh-my-gah", fast_w8a8_prefill=True)
        self.assertEqual(plan_w8a8["actor"]["env"]["ORA_MIXED_PREFILL_W8A8"], "1")
        self.assertIsNotNone(plan["thinker"])
        self.assertIn("--dflash", plan["thinker"]["cmd"])

    def test_04_decode_kernel_installer_respects_opt_flag(self) -> None:
        with patch.dict(os.environ, {"ORA_OPT_KERNELS": "0"}), ExitStack() as stack:
            status = dar._install_sm120_decode_kernels(stack)
        self.assertEqual(status, {"w4a4_decode": False, "w8a16_decode": False})

    def test_05_strict_bf16_vit_default_and_guard(self) -> None:
        # All oh-my-gah YAML configs default vit_fp8=False (strict BF16 ViT)
        for name in ("pair_2gpu_oh_my_gah_nvfp4.yaml", "single_gpu_actor_oh_my_gah_nvfp4.yaml"):
            cfg = load_deployment_config(CONFIGS_DIR / name)
            self.assertFalse(cfg.actor.vit_fp8, msg=name)
            self.assertFalse(cfg.thinker.vit_fp8, msg=name)
            plan = cfg.build_launch_plan(runtime_profile="oh-my-gah")
            self.assertEqual(plan["actor"]["env"]["ORA_VIT_FP8"], "0")
            if plan["thinker"] is not None:
                self.assertEqual(plan["thinker"]["env"]["ORA_VIT_FP8"], "0")

        # DirectActorConfig exports ORA_VIT_FP8=0 when strict_bf16_vit=True
        dc = dar.DirectActorConfig("/tmp/policy-nvfp4", profile="oh-my-gah")
        self.assertTrue(dc.strict_bf16_vit)
        self.assertEqual(dc.environment()["ORA_VIT_FP8"], "0")

        # verify_strict_bf16_vit passes on clean BF16 visual model and fails closed if patched
        clean_vis = SimpleNamespace(_ora_hybrid_fp8=False, blocks=[SimpleNamespace(), SimpleNamespace()])
        self.assertTrue(dar.verify_strict_bf16_vit(clean_vis))
        dirty_vis = SimpleNamespace(_ora_hybrid_fp8=True, blocks=[])
        with self.assertRaisesRegex(RuntimeError, "Hybrid FP8"):
            dar.verify_strict_bf16_vit(dirty_vis)
        dirty_blk = SimpleNamespace(_ora_hybrid_fp8=False, blocks=[SimpleNamespace(_ora_hybrid_fp8=True)])
        with self.assertRaisesRegex(RuntimeError, "block 0"):
            dar.verify_strict_bf16_vit(dirty_blk)

    def test_06_persistent_graph_eligibility_standalone_and_debug_fields(self) -> None:
        import asyncio
        from unittest.mock import Mock
        from ora_ora.serving.direct_actor_server import DirectBackend

        # _can_use_fixed_graph allows standalone sessions (resident_tokens==0, physical_tokens>0)
        # and does not kick debug_fields callers off the persistent graph by default
        fake = SimpleNamespace(_can_capture=True, resident_tokens=0, physical_tokens=0)
        can_use = dar.DirectActorRunner._can_use_fixed_graph
        self.assertFalse(can_use(fake, prompt=None, route_stats=None))
        fake.physical_tokens = 922
        self.assertTrue(can_use(fake, prompt=None, route_stats=None))
        self.assertFalse(can_use(fake, prompt=None, route_stats={}))
        self.assertFalse(can_use(fake, prompt="pick up", route_stats=None))

        # DirectBackend with debug_fields=True passes route_stats=None (stays on persistent graph!)
        # and still emits BackendDebugEvent containing runner.diagnostics() counters
        runner = Mock(turn=1, resident_tokens=0)
        runner.step_action_jpegs.return_value = dar.DirectStepResult([1, 2, 3, 4, 5], [], 57.0, True, 0, 5)
        runner.diagnostics.return_value = {
            "fixed_graph_replays": 79,
            "fixed_graph_captures": 1,
            "generic_prefill_fallbacks": 1,
            "w4a4_decode_hits": 128,
            "w8a16_decode_hits": 176,
            "w8a8_prefill_hits": 88,
            "vit_bf16_verified": True,
        }
        backend = DirectBackend(runner)
        backend.context = SimpleNamespace(session_id="s0", debug_fields=True)
        backend.prompt = "pick up"
        obs = SimpleNamespace(action_temperature=0, temperature=0)

        class _FakeRoute:
            ACTION = "action"

        fake_backend_mod = SimpleNamespace(
            BackendActionResult=lambda **kw: ("action", kw),
            BackendDebugEvent=lambda **kw: ("debug", kw),
            BackendRouteEvent=lambda **kw: ("route", kw),
            Route=_FakeRoute,
        )

        async def _collect():
            return [ev async for ev in backend.infer(obs)]

        with patch.dict(sys.modules, {"ora.inference.streaming.backend": fake_backend_mod}):
            events = asyncio.run(_collect())

        self.assertIsNone(runner.step_action_jpegs.call_args.kwargs["route_stats"])
        debug_ev = next(kw for kind, kw in events if kind == "debug")
        self.assertEqual(debug_ev["fields"]["server.fixed_graph_replays"], 79)
        self.assertTrue(debug_ev["fields"]["server.vit_bf16_verified"])


if __name__ == "__main__":
    unittest.main()
