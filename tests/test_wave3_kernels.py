# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for Wave-3 SM120 epilogue/norm and full-attention kernel packaging & wiring."""

from __future__ import annotations

import os
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import ora_ora.kernels as kernels
from ora_ora.serving import direct_actor_runtime as runtime

KERNELS_DIR = Path(__file__).resolve().parents[1] / "ora_ora" / "kernels"


class TestWave3KernelPackaging(unittest.TestCase):
    def test_lazy_import_without_site_packages(self) -> None:
        code = """
import os, sys
before = dict(os.environ)
import ora_ora.kernels
import ora_ora.kernels.wave3_epilogue_norm_sm120
import ora_ora.kernels.attn_sm120
assert not {'torch', 'sglang', 'triton', 'numpy', 'cuda'}.intersection(sys.modules)
assert before == dict(os.environ)
"""
        subprocess.run(
            [sys.executable, "-B", "-S", "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

    def test_packaged_sources_exports_and_compile(self) -> None:
        expected_files = (
            "wave3_epilogue_norm_sm120.py",
            "_wave3_epilogue_norm_sm120_impl.py",
            "wave3_epilogue_norm_sm120.cu",
            "attn_sm120.py",
            "_attn_sm120_impl.py",
            "attn_sm120.cu",
        )
        with tempfile.TemporaryDirectory() as td:
            for name in expected_files:
                path = KERNELS_DIR / name
                self.assertTrue(path.is_file(), f"Missing packaged kernel artifact: {name}")
                if name.endswith(".py"):
                    py_compile.compile(str(path), cfile=str(Path(td) / f"{name}c"), doraise=True)

        for export_name in (
            "fused_silu_mul_nvfp4_quant_sm120",
            "fused_silu_mul_dual_fp4_sm120",
            "fused_add_rmsnorm_quant_sm120",
            "preallocate_wave3_epilogue_sm120",
            "fused_qknorm_mrope_kvappend_sm120",
            "attn_decode_sm120",
            "attn_prefill_sm120",
            "attn_sm120_forward",
            "preallocate_attn_sm120",
        ):
            self.assertIn(export_name, kernels.__all__)
            self.assertTrue(callable(getattr(kernels, export_name)))

    def test_cpu_tensors_rejected_before_cuda_import(self) -> None:
        cpu_t = SimpleNamespace(is_cuda=False)
        with self.assertRaisesRegex(ValueError, "CUDA tensor"):
            kernels.fused_silu_mul_nvfp4_quant_sm120(cpu_t, cpu_t)
        with self.assertRaisesRegex(ValueError, "CUDA tensor"):
            kernels.fused_add_rmsnorm_quant_sm120(cpu_t, cpu_t, cpu_t)
        with self.assertRaisesRegex(ValueError, "CUDA tensor"):
            kernels.attn_sm120_forward(cpu_t, cpu_t, cpu_t, cpu_t, cpu_t, cpu_t, cpu_t, cpu_t, cpu_t, cpu_t)
        with self.assertRaisesRegex(ValueError, "CUDA tensor"):
            kernels.attn_decode_sm120(cpu_t, cpu_t, cpu_t, cpu_t, cpu_t, cpu_t)
        with self.assertRaisesRegex(ValueError, "CUDA tensor"):
            kernels.attn_prefill_sm120(cpu_t, cpu_t, cpu_t, cpu_t, cpu_t, cpu_t)


class TestWave3DirectActorWiring(unittest.TestCase):
    def test_fuse_layer_wave3_all_m_and_input_norm_prefill_dispatch(self) -> None:
        layer = Mock()
        norm = layer.post_attention_layernorm
        in_norm = layer.input_layernorm
        orig_in_norm = in_norm.forward
        gate, down = layer.mlp.gate_up_proj, layer.mlp.down_proj
        gate_out = SimpleNamespace(ndim=2, shape=(4, 24576))
        gate.return_value = (gate_out, None)
        down.return_value = ("mlp_out", None)

        w3_mod = Mock()
        w3_mod.fused_add_rmsnorm_quant_sm120.return_value = ("q_out", "s_out")
        w3_mod.fused_silu_mul_nvfp4_quant_sm120.return_value = ("fp4_act", "fp4_sf")

        runner = SimpleNamespace(_in_fixed_prefill=True, _fixed_prefill_linear_mode="w8a8")
        counters = {"wave3_epilogue_hits": 0, "wave3_norm_quant_hits": 0, "wave3_silu_fp4_hits": 0}
        prefill_scratch = (
            SimpleNamespace(shape=(928, 4096)),
            SimpleNamespace(shape=(928, 4096)),
            SimpleNamespace(shape=(928,)),
        )

        runtime._fuse_layer(
            layer,
            runner=runner,
            counters=counters,
            w3_mod=w3_mod,
            use_cached_load=True,
            prefill_scratch=prefill_scratch,
        )

        # 1. Small-M decode M=4 hits Wave-3 fused Add+RMSNorm+NVFP4 directly!
        x_small = SimpleNamespace(ndim=2, shape=(4, 4096))
        res_small = SimpleNamespace(ndim=2, shape=(4, 4096))
        out_q, out_res = norm.forward(x_small, res_small)
        self.assertEqual(out_q, ("q_out", "s_out"))
        self.assertIs(out_res, res_small)
        w3_mod.fused_add_rmsnorm_quant_sm120.assert_called_once_with(
            x_small, res_small, norm.weight,
            mode="nvfp4", global_sf=gate.input_scale_inv,
            eps=norm.variance_epsilon, add_one_weight=True,
        )

        # 2. MLP forward hits Wave-3 fused SiLU*Mul+AWQ+NVFP4 with pre_quant_scale!
        self.assertEqual(layer.mlp.forward(("q_out", "s_out")), "mlp_out")
        w3_mod.fused_silu_mul_nvfp4_quant_sm120.assert_called_once_with(
            gate_out, down.input_scale_inv,
            pre_quant_scale=down.pre_quant_scale,
            use_cached_load=True,
        )
        down.assert_called_once_with(("fp4_act", "fp4_sf"))

        # 3. input_layernorm fuses W8A8 FP8 quant during fixed-bucket prefill
        x_pref = SimpleNamespace(ndim=2, shape=(runtime._PREFILL_BUCKET, 4096))
        res_pref = SimpleNamespace(ndim=2, shape=(runtime._PREFILL_BUCKET, 4096))
        pq_w8a8, r_out = in_norm.forward(x_pref, res_pref)
        self.assertIsInstance(pq_w8a8, runtime._PreQuantTuple)
        self.assertEqual(tuple(pq_w8a8), ("q_out", "s_out"))
        self.assertIs(r_out, res_pref)

        # 4. input_layernorm fuses W8A16 FP16 prep (single L2-hot scratch, zero norm_bf16 write!)
        runner._fixed_prefill_linear_mode = "w8a16"
        pq_w8a16, _ = in_norm.forward(x_pref, res_pref)
        self.assertIsInstance(pq_w8a16, runtime._PreQuantTuple)
        self.assertEqual(tuple(pq_w8a16), ("q_out", "s_out"))

        # 5. Outside fixed prefill, input_layernorm falls back to original
        runner._in_fixed_prefill = False
        self.assertIs(in_norm.forward(x_pref, res_pref), orig_in_norm.return_value)
        self.assertEqual(counters["wave3_epilogue_hits"], 4)
        self.assertEqual(counters["wave3_norm_quant_hits"], 3)
        self.assertEqual(counters["wave3_silu_fp4_hits"], 1)

    def test_prefill_wrappers_accept_prequant_tuples(self) -> None:
        w8a8_counters = {"w8a8_prefill_hits": 0}
        w8a8 = runtime._W8A8Prefill.__new__(runtime._W8A8Prefill)
        w8a8.mod = Mock()
        w8a8.counters = w8a8_counters
        layer = Mock()
        q_fp8 = SimpleNamespace(shape=(runtime._PREFILL_BUCKET, 4096))
        scale_a = SimpleNamespace(shape=(runtime._PREFILL_BUCKET,))
        out = w8a8.apply(layer, runtime._PreQuantTuple((q_fp8, scale_a)))
        self.assertIs(out, w8a8.mod.w8a8_gemm_fp16acc_sm120.return_value)
        self.assertEqual(w8a8_counters["w8a8_prefill_hits"], 1)

        w8a16_counters = {"w8a16_prefill_hits": 0}
        w8a16 = runtime._W8A16Prefill.__new__(runtime._W8A16Prefill)
        w8a16.mod = Mock()
        w8a16.counters = w8a16_counters
        x_f16 = SimpleNamespace(shape=(runtime._PREFILL_BUCKET, 4096))
        norm_bf16 = SimpleNamespace(shape=(runtime._PREFILL_BUCKET, 4096))

        wide_layer = Mock()
        wide_layer.weight.shape = (10240, 4096)
        self.assertIs(
            w8a16.apply(wide_layer, runtime._PreQuantTuple((x_f16, scale_a))),
            w8a16.mod.w8a16_prefill_gemm_prepped_sm120.return_value,
        )
        narrow_layer = Mock()
        narrow_layer.weight.shape = (64, 4096)
        self.assertIs(
            w8a16.apply(narrow_layer, runtime._PreQuantTuple((x_f16, scale_a))),
            w8a16.mod.w8a16_prefill_gemm_prepped_sm120.return_value,
        )
        self.assertEqual(w8a16_counters["w8a16_prefill_hits"], 2)

    def test_attn_sm120_installer_respects_env_toggles(self) -> None:
        with patch.dict(os.environ, {"ORA_ATTN_SM120": "0"}):
            self.assertFalse(runtime._install_sm120_attn_kernels(Mock(), Mock()))
        with patch.dict(os.environ, {"ORA_OPT_KERNELS": "0"}):
            self.assertFalse(runtime._install_sm120_attn_kernels(Mock(), Mock()))


if __name__ == "__main__":
    unittest.main()
