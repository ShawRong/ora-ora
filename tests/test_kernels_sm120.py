# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU-only packaging/dispatch contracts and SM120 numerical checks for active kernels."""

from __future__ import annotations

import ctypes
import importlib.util
import inspect
import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ora_ora import kernels
from ora_ora.kernels import (
    FusedNormQuantNVFP4SM120 as Fused,
    VitW16A16SM120Engine,
    attn_decode_sm120,
    attn_prefill_sm120,
    attn_sm120_forward,
    fused_add_rmsnorm_quant_sm120,
    fused_qknorm_mrope_kvappend_sm120,
    fused_silu_mul_dual_fp4_sm120,
    fused_silu_mul_nvfp4_quant_sm120,
    gdn_decode_sm120,
    gdn_prefill_sm120,
    preallocate_attn_sm120,
    preallocate_gdn_sm120,
    preallocate_w8a16_prefill_buffers,
    preallocate_wave3_epilogue_sm120,
    prepare_w4a4_prefill_sm120,
    vit_fa_d72_fp16,
    vit_fused_add_ln_d1152,
    vit_fused_qk_rope_inplace,
    vit_h16816_gemm,
    w4a4_decode_mm_fp4_sm120,
    w4a4_prefill_sm120,
    w8a16_decode_sm120,
    w8a16_dual_proj_sm120,
    w8a16_prefill_linear_sm120,
)
from ora_ora.kernels.w4a4_decode_sm120 import _select_k_warps
from ora_ora.kernels.w4a4_prefill_sm120 import select_tail_mma_n
from ora_ora.kernels.w8a16_decode_sm120 import _select_config

try:
    import torch
except ImportError:
    torch = None

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNELS_DIR = REPO_ROOT / "ora_ora" / "kernels"


class TestKernelPackagingAndCPUContracts(unittest.TestCase):
    def test_lazy_imports_without_gpu_packages(self) -> None:
        code = """
import os, sys
before = dict(os.environ)
from ora_ora.kernels import *
import ora_ora.kernels.wave3_epilogue_norm_sm120
import ora_ora.kernels.attn_sm120
assert 'w4a4_decode_mm_fp4_sm120' in globals()
assert 'w8a16_decode_sm120' in globals()
assert 'VitW16A16SM120Engine' in globals()
assert not {'torch', 'triton', 'cutlass', 'sglang', 'cuda'}.intersection(sys.modules)
assert before == dict(os.environ)
"""
        subprocess.run([sys.executable, "-B", "-S", "-c", code], cwd=REPO_ROOT, check=True)

    def test_packaged_sources_exports_and_compile(self) -> None:
        expected_files = (
            "w4a4_decode_sm120.py",
            "w4a4_decode_sm120.cu",
            "w4a4_prefill_sm120.py",
            "_w4a4_prefill_sm120_impl.py",
            "w8a16_decode_sm120.py",
            "w8a16_prefill_sm120.py",
            "_w8a16_prefill_sm120_impl.py",
            "w8a16_prefill_sm120.cu",
            "vit_w16a16_sm120.py",
            "_vit_w16a16_sm120_impl.py",
            "vit_w16a16_sm120.cu",
            "gdn_sm120.py",
            "_gdn_sm120_impl.py",
            "gdn_sm120.cu",
            "wave3_epilogue_norm_sm120.py",
            "_wave3_epilogue_norm_sm120_impl.py",
            "wave3_epilogue_norm_sm120.cu",
            "attn_sm120.py",
            "_attn_sm120_impl.py",
            "attn_sm120.cu",
            "fused_norm_nvfp4_sm120.py",
        )
        with tempfile.TemporaryDirectory() as td:
            for name in expected_files:
                path = KERNELS_DIR / name
                self.assertTrue(path.is_file(), f"Missing packaged kernel artifact: {name}")
                if name.endswith(".py"):
                    py_compile.compile(str(path), cfile=str(Path(td) / f"{name}c"), doraise=True)

        for sym in (
            "w4a4_decode_mm_fp4_sm120",
            "w4a4_prefill_sm120",
            "w8a16_decode_sm120",
            "w8a16_prefill_linear_sm120",
            "VitW16A16SM120Engine",
            "gdn_decode_sm120",
            "gdn_prefill_sm120",
            "fused_silu_mul_nvfp4_quant_sm120",
            "fused_silu_mul_dual_fp4_sm120",
            "fused_add_rmsnorm_quant_sm120",
            "preallocate_wave3_epilogue_sm120",
            "fused_qknorm_mrope_kvappend_sm120",
            "attn_decode_sm120",
            "attn_prefill_sm120",
            "attn_sm120_forward",
            "preallocate_attn_sm120",
            "FusedNormQuantNVFP4SM120",
        ):
            self.assertIn(sym, kernels.__all__)
            getattr(kernels, sym)

    def test_cpu_fail_closed_and_tile_selectors(self) -> None:
        cpu = SimpleNamespace(is_cuda=False)
        for fn in (
            lambda: w4a4_decode_mm_fp4_sm120(cpu, cpu, cpu, cpu, cpu),
            lambda: w4a4_prefill_sm120(cpu, cpu, cpu, cpu),
            lambda: w8a16_decode_sm120(cpu, cpu, cpu),
            lambda: w8a16_dual_proj_sm120(cpu, cpu, cpu, cpu, cpu),
            lambda: w8a16_prefill_linear_sm120(cpu, cpu, cpu),
            lambda: gdn_decode_sm120(cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu),
            lambda: gdn_prefill_sm120(cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu),
            lambda: vit_h16816_gemm(cpu, cpu),
            lambda: vit_fa_d72_fp16(cpu, cpu, 16, 0.1),
            lambda: vit_fused_qk_rope_inplace(cpu, cpu, cpu),
            lambda: vit_fused_add_ln_d1152(cpu, None, None, cpu, cpu),
            lambda: Fused.gemma(cpu, cpu, cpu, cpu),
            lambda: Fused.silu_awq(cpu, cpu, cpu),
            lambda: fused_silu_mul_nvfp4_quant_sm120(cpu, cpu),
            lambda: fused_add_rmsnorm_quant_sm120(cpu, cpu, cpu),
            lambda: attn_sm120_forward(cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu),
            lambda: attn_decode_sm120(cpu, cpu, cpu, cpu, cpu, cpu),
            lambda: attn_prefill_sm120(cpu, cpu, cpu, cpu, cpu, cpu),
        ):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                fn()

        # VIT16-BUG-01 hardening: split_k > 3 must raise ValueError
        with self.assertRaisesRegex(ValueError, "split_k"):
            vit_fused_add_ln_d1152(cpu, cpu, None, cpu, cpu, split_k=4)
        with self.assertRaisesRegex(ValueError, "Unsupported mode"):
            VitW16A16SM120Engine(None, [], mode="bad_mode")

        # W4A4PRE-BUG-01 guard: swizzle_m <= 0 or non-int rejected before CUDA launch
        for bad_sw in (0, -4, True, 1.5):
            with self.assertRaises(ValueError):
                prepare_w4a4_prefill_sm120(swizzle_m=bad_sw)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                w4a4_prefill_sm120(cpu, cpu, cpu, cpu, swizzle_m=bad_sw)  # type: ignore[arg-type]

        # SM120 tile heuristics for Ora MLP & Attn/GDN shapes
        self.assertEqual(select_tail_mma_n(928), 2)
        self.assertEqual(select_tail_mma_n(917), 2)
        self.assertEqual(select_tail_mma_n(1024), 8)
        self.assertEqual(_select_k_warps(24576, 4096), 1)
        self.assertEqual(_select_k_warps(4096, 12288), 6)
        self.assertEqual(_select_config(1, 64, 4096), (8, 1, 0, True))
        self.assertEqual(_select_config(1, 12288, 4096), (4, 1, 0, False))
        self.assertEqual(_select_config(5, 12288, 4096), (4, 2, 0, False))
        self.assertEqual(_select_config(5, 10240, 4096), (4, 2, 680, False))


class TestAttentionContract(unittest.TestCase):
    def test_public_signatures_and_device_length_reaches_all_consumers(self) -> None:
        for fn in (attn_decode_sm120, attn_prefill_sm120, attn_sm120_forward):
            arg = inspect.signature(fn).parameters["kv_len_dev"]
            self.assertEqual(arg.kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertIsNone(arg.default)
        cu = (KERNELS_DIR / "attn_sm120.cu").read_text()
        self.assertIn("kv_len_ptr ? kv_len_ptr[0] : kv_len_scalar", cu)
        self.assertIn("kv_len > capacity - base", cu)
        self.assertEqual(cu.count("live_kv_len(kv_indptr, kv_len_ptr, kv_capacity)"), 3)
        self.assertEqual(cu.count("kv_indptr[1]"), 1)
        self.assertIn("if (pos >= kv_len) return;", cu)
        self.assertIn("if (kv_start < kv_end)", cu)
        self.assertIn("dim3 g1(num_splits, HKV, 1)", cu)
        self.assertIn("dim3 g_gath((max_kv_len + 7) >> 3, HKV, 1)", cu)
        self.assertIn("dim3 g(2, HKV, (M + 15) >> 4)", cu)
        for kernel, n in (
            ("attn_decode_split_sm120_kernel", 4),
            ("attn_prefill_8w64_split2_sm120_kernel", 2),
            ("gather_kv_bf16_to_f16_sm120_kernel", 1),
        ):
            launches = re.findall(rf"{kernel}(?:<[^>]+>)?<<<.*?;(?=\s)", cu, flags=re.DOTALL)
            self.assertEqual(len(launches), n)
            for launch in launches:
                self.assertIn("kv_len_ptr", launch)
                self.assertEqual(launch.count("("), launch.count(")"))

    @unittest.skipIf(torch is None, "requires CPU PyTorch")
    def test_ctypes_abi_and_fixed_capacity_with_variable_device_length(self) -> None:
        from ora_ora.kernels import _attn_sm120_impl as impl

        class DeviceTensor(torch.Tensor):
            @property
            def is_cuda(self):
                return True

            def item(self):
                raise AssertionError("host read during capture")

        def device_tensor(*shape, dtype=torch.bfloat16):
            return torch.zeros(*shape, dtype=dtype).as_subclass(DeviceTensor)

        self.enterContext(patch.object(impl, "_LIB", None))
        with patch.object(impl, "_default_so_path", return_value=Path(__file__)), patch.object(ctypes, "CDLL"):
            lib = impl._load_lib()
        src = impl._CU_PATH.read_text()
        for name in ("launch_attn_decode_sm120", "launch_attn_prefill_sm120"):
            signature = re.search(rf"int {name}\(([^)]+)\)", src).group(1)
            types = {"int": ctypes.c_int, "float": ctypes.c_float, "int64_t": ctypes.c_int64}
            expected = [types.get(arg.strip().split(" ")[0], ctypes.c_void_p) for arg in signature.split(",")]
            self.assertEqual(getattr(lib, name).argtypes, expected)
            getattr(lib, name).return_value = 0
        fake = Mock(q_buf=device_tensor(12, 16, 256))
        scratch = self.enterContext(patch.object(impl, "get_scratch", return_value=fake))
        self.enterContext(patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=3)))
        fused = self.enterContext(patch.object(impl, "fused_qknorm_mrope_kvappend_sm120"))
        indices = device_tensor(24576, dtype=torch.int32)
        indptr = device_tensor(2, dtype=torch.int32)
        length = device_tensor(1, dtype=torch.int32)
        cache = device_tensor(2, 4, 256)

        def run(m, live):
            qkv = device_tensor(m, 10240)
            return attn_sm120_forward(
                qkv, None, None, None, None, None, cache, cache, indices, indptr,
                kv_len_dev=live, max_kv_len=32, out=device_tensor(m, 16, 256),
            )

        for m in (1, 3, 4, 5, 8, 9, 12):
            launcher = lib.launch_attn_decode_sm120 if m <= 8 else lib.launch_attn_prefill_sm120
            for n in (32, 1345, 24576):
                length.fill_(n)
                run(m, length)
                args = launcher.call_args.args
                self.assertEqual(len(args), len(launcher.argtypes))
                self.assertEqual(args[4:7], (indices.data_ptr(), indptr.data_ptr(), length.data_ptr()))
                self.assertEqual(args[11:13] if m <= 8 else args[13:15], (m, 24576))
                if m <= 8:
                    self.assertEqual(args[15], impl._auto_num_splits(24576, m))
                else:
                    self.assertEqual(scratch.call_args.kwargs["need_kv"], 24576)
            run(m, None)
            args = launcher.call_args.args
            self.assertEqual(args[6], 0)
            self.assertEqual(args[15] if m <= 8 else args[14], 1 if m <= 8 else 32)
        fused.reset_mock()
        for bad in (torch.zeros(1, dtype=torch.int32), device_tensor(1), device_tensor(2, dtype=torch.int32)):
            with self.assertRaisesRegex(ValueError, "kv_len_dev"):
                run(1, bad)
        fused.assert_not_called()


class TestSM120Numerical(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if importlib.util.find_spec("torch") is None:
            raise unittest.SkipTest("PyTorch unavailable")
        import torch as _torch

        if not _torch.cuda.is_available() or _torch.cuda.get_device_capability(0) != (12, 0):
            raise unittest.SkipTest("SM120 required")
        cls.torch = _torch
        cls.rng = _torch.Generator(device="cuda:0").manual_seed(777)

    def rand(self, *shape):
        return self.torch.randn(shape, device="cuda:0", dtype=self.torch.bfloat16, generator=self.rng)

    def test_fused_norm_and_quant(self) -> None:
        torch_mod = self.torch
        x, r = self.rand(5, 4096), self.rand(5, 4096)
        w = self.rand(4096) * 0.1
        g = torch_mod.tensor([64.0], device=x.device)
        z = x.float() + r.float()
        ref = z * torch_mod.rsqrt(z.square().mean(1, keepdim=True) + 1e-6) * (1 + w.float())
        y, residual = Fused.gemma_bf16(x, r, w)
        torch_mod.testing.assert_close(y.float(), ref, rtol=0.005, atol=1e-5)
        self.assertTrue(torch_mod.equal(residual, z.bfloat16()))
        q, s, res = Fused.gemma(x, r, w, g)
        self.assertTrue(torch_mod.equal(res, residual))
        self.assertEqual(s.shape, (128, 256))
        with self.assertRaises(ValueError):
            Fused.gemma(x, r, w, g, out=(q, s, x))
        Fused.gemma_bf16(x, r, w, out=(x, r))
        self.assertTrue(torch_mod.equal(x, y) and torch_mod.equal(r, residual))
        for m in (1, 16, 129):
            gate = self.rand(m, 24576).zero_()
            q, s = Fused.silu_awq(gate, self.rand(12288).abs(), g)
            self.assertEqual(q.shape, (m, 6144))
            self.assertEqual(int(q.count_nonzero() + s.count_nonzero()), 0)

    def test_reference_bytes(self) -> None:
        if not all(importlib.util.find_spec(name) for name in ("flashinfer", "sgl_kernel", "sglang")):
            self.skipTest("SGLang and FlashInfer references unavailable")
        from flashinfer import fp4_quantize
        from sgl_kernel import gemma_fused_add_rmsnorm
        from sglang.kernels.ops.activation.activation import silu_and_mul

        torch_mod = self.torch
        g = torch_mod.tensor([64.0], device="cuda:0", dtype=torch_mod.float32)
        for m in (5, 129):
            x, r, w = self.rand(m, 4096), self.rand(m, 4096), self.rand(4096)
            q, s, residual = Fused.gemma(x, r, w, g)
            gemma_fused_add_rmsnorm(x, r, w, 1e-6)
            self.assertTrue(torch_mod.equal(residual.view(torch_mod.uint8), r.view(torch_mod.uint8)))
            gate, scale = self.rand(m, 24576), self.rand(12288).abs()
            y = gate.new_empty((m, 12288))
            silu_and_mul(gate, y)
            for value, packed in ((x, (q, s)), (y * scale, Fused.silu_awq(gate, scale, g))):
                ref = fp4_quantize(value, g, sf_vec_size=16, is_sf_swizzled_layout=True)
                for actual, expected in zip(packed, ref, strict=True):
                    self.assertTrue(torch_mod.equal(actual.view(torch_mod.uint8), expected.view(torch_mod.uint8)))


if __name__ == "__main__":
    unittest.main()
