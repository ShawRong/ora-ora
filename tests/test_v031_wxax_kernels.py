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
    w4a4_decode_mm_fp4_sm120,
    w8a16_decode_sm120,
    w8a16_dual_proj_sm120,
    w8a8_gemm_fp16acc_sm120,
    w8a8_prefill_linear_fp16acc,
)
from ora_ora.kernels.w4a4_decode_sm120 import _select_k_warps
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
            lambda: w8a16_decode_sm120(cpu, cpu, cpu),
            lambda: w8a16_dual_proj_sm120(cpu, cpu, cpu, cpu, cpu),
            lambda: per_token_quant_fp8_fp16safe(cpu),
            lambda: w8a8_gemm_fp16acc_sm120(cpu, cpu, cpu, cpu),
            lambda: w8a8_prefill_linear_fp16acc(cpu, cpu, cpu),
        ):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                fn()

        # Verify SM120 tile heuristics for Ora MLP & Attn/GDN shapes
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
        self.assertEqual(plan["actor"]["env"]["ORA_MIXED_PREFILL_W8A8"], "1")
        self.assertIsNotNone(plan["thinker"])
        self.assertIn("--dflash", plan["thinker"]["cmd"])

    def test_04_decode_kernel_installer_respects_opt_flag(self) -> None:
        with patch.dict(os.environ, {"ORA_OPT_KERNELS": "0"}), ExitStack() as stack:
            status = dar._install_sm120_decode_kernels(stack)
        self.assertEqual(status, {"w4a4_decode": False, "w8a16_decode": False})


if __name__ == "__main__":
    unittest.main()
