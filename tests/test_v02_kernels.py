"""Dependency-free dispatch tests and SM120 numerical checks."""

import importlib.util
import subprocess
import sys
from types import SimpleNamespace
import unittest

from ora_ora.kernels import (
    DualPassFP8LinearSM120,
    FusedNormQuantNVFP4SM120 as Fused,
    HybridFP8VisionSM120,
    SingleGemmThreeTermNVFP4SM120,
    install_hybrid_fp8_vision,
    try_fp8_linear,
)
from ora_ora.kernels.fp8_fp16acc_sm120 import _tile


class TestKernelDispatch(unittest.TestCase):
    def test_import_without_gpu_packages(self) -> None:
        subprocess.run([sys.executable, "-B", "-S", "-c", """
import sys
from ora_ora.kernels import *
assert not set(sys.modules).intersection({"torch", "triton", "cutlass", "sglang", "cuda"})
"""], check=True)

    def test_verified_tiles(self) -> None:
        for m in (16, 32, 64, 128, 917):
            for n in (64, 4096, 10240, 12288):
                bm, bn, bk, warps, stages = _tile(m, n, 4096)
                self.assertEqual(n % bn, 0)
                self.assertEqual(4096 % bk, 0)
                self.assertIn(bm, (16, 32, 64))
                self.assertIn(warps, (2, 4))
                self.assertIn(stages, (3, 4))
        self.assertEqual(_tile(917, 12288, 4096), (64, 128, 64, 4, 4))
        for shape in ((1, 64, 4096), (16, 65, 4096), (16, 64, 2048), (918, 4096, 4096)):
            self.assertIsNone(_tile(*shape))

    def test_cpu_fallback(self) -> None:
        cpu = SimpleNamespace(is_cuda=False)
        self.assertIsNone(try_fp8_linear(cpu, cpu, cpu))
        self.assertIsNone(try_fp8_linear(None, None, None, bias=object()))
        for fn in (lambda: DualPassFP8LinearSM120(cpu, cpu),
                   lambda: SingleGemmThreeTermNVFP4SM120(cpu),
                   lambda: Fused.gemma(cpu, cpu, cpu, cpu),
                   lambda: Fused.silu_awq(cpu, cpu, cpu)):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                fn()

    def test_vision_installation_guards(self) -> None:
        self.assertIs(install_hybrid_fp8_vision, HybridFP8VisionSM120.install)
        model = SimpleNamespace(blocks=[object()] * 26)
        with self.assertRaisesRegex(ValueError, "27-block"):
            install_hybrid_fp8_vision(model)
        self.assertFalse(hasattr(model, "_ora_hybrid_fp8"))
        model._ora_hybrid_fp8 = True
        self.assertFalse(install_hybrid_fp8_vision(model))


class TestSM120(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if importlib.util.find_spec("torch") is None:
            raise unittest.SkipTest("PyTorch unavailable")
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
            raise unittest.SkipTest("SM120 required")
        cls.torch = torch
        cls.rng = torch.Generator(device="cuda:0").manual_seed(777)

    def rand(self, *shape):
        return self.torch.randn(shape, device="cuda:0", dtype=self.torch.bfloat16, generator=self.rng)

    def test_projections(self) -> None:
        torch = self.torch
        x, w = self.rand(16, 4096) * 0.25, self.rand(64, 4096) * 0.05
        x[:, ::100] *= 6
        scale = w.float().abs().amax(1) / 448
        q = (w.float() / scale[:, None]).to(torch.float8_e4m3fn)
        linear = DualPassFP8LinearSM120(q, scale)
        self.assertIs(linear.weight, q)
        y = linear(x)
        ref = x.float() @ q.float().T * scale
        self.assertLess(float((y - ref).norm() / ref.norm()), 0.01)
        self.assertTrue(torch.equal(try_fp8_linear(x[None], q, scale)[0], y))
        self.assertIsNone(try_fp8_linear(x[:1], q, scale))
        self.assertIsNone(try_fp8_linear(x, q.T.contiguous().T, scale))
        nv = SingleGemmThreeTermNVFP4SM120(w)
        ref = (x @ w.T).float()
        self.assertLess(float((nv(x) - ref).norm() / ref.norm()), 0.02)

    def test_fused_norm_and_quant(self) -> None:
        torch = self.torch
        x, r = self.rand(5, 4096), self.rand(5, 4096)
        w = self.rand(4096) * 0.1
        g = torch.tensor([64.0], device=x.device)
        z = x.float() + r.float()
        ref = z * torch.rsqrt(z.square().mean(1, keepdim=True) + 1e-6) * (1 + w.float())
        y, residual = Fused.gemma_bf16(x, r, w)
        torch.testing.assert_close(y.float(), ref, rtol=0.005, atol=1e-5)
        self.assertTrue(torch.equal(residual, z.bfloat16()))
        q, s, res = Fused.gemma(x, r, w, g)
        self.assertTrue(torch.equal(res, residual))
        self.assertEqual(s.shape, (128, 256))
        with self.assertRaises(ValueError):
            Fused.gemma(x, r, w, g, out=(q, s, x))
        Fused.gemma_bf16(x, r, w, out=(x, r))
        self.assertTrue(torch.equal(x, y) and torch.equal(r, residual))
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

        torch = self.torch
        g = torch.tensor([64.0], device="cuda:0", dtype=torch.float32)
        for m in (5, 129):
            x, r, w = self.rand(m, 4096), self.rand(m, 4096), self.rand(4096)
            q, s, residual = Fused.gemma(x, r, w, g)
            gemma_fused_add_rmsnorm(x, r, w, 1e-6)
            self.assertTrue(torch.equal(residual.view(torch.uint8), r.view(torch.uint8)))
            gate, scale = self.rand(m, 24576), self.rand(12288).abs()
            y = gate.new_empty((m, 12288))
            silu_and_mul(gate, y)
            for value, packed in ((x, (q, s)), (y * scale, Fused.silu_awq(gate, scale, g))):
                ref = fp4_quantize(value, g, sf_vec_size=16, is_sf_swizzled_layout=True)
                for actual, expected in zip(packed, ref, strict=True):
                    self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))

    def test_vision_primitives(self) -> None:
        from ora_ora.kernels.vit_fp8_sm120 import _kernels

        torch = self.torch
        quant, rotate = _kernels()
        x, r = self.rand(8, 1152), self.rand(8, 1152)
        w, b = self.rand(1152), self.rand(1152)
        q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        s = torch.empty((8, 1), device=x.device)
        summed = x + r
        quant[(8,)](x, w, b, q, s, r, 1152, 2048, True, 1e-6, num_warps=4)
        self.assertTrue(torch.equal(x, summed))
        ref = torch.nn.functional.layer_norm(summed.float(), (1152,), w.float(), b.float(), 1e-6)
        self.assertLess(float((q.float() * s - ref).norm() / ref.norm()), 0.04)
        quant[(8,)](x, None, None, q, s, None, 1152, 2048, False, 0., num_warps=8)
        ref = torch.nn.functional.gelu(x.float(), approximate="tanh")
        self.assertLess(float((q.float() * s - ref).norm() / ref.norm()), 0.04)
        z, angle = self.rand(8, 48, 72), self.rand(8, 36).float()
        buf = self.rand(8, 32, 72)
        rotate[(8,)](z, angle.cos(), angle.sin(), buf, num_warps=4)
        a, b = z[:, :32].float().chunk(2, dim=-1)
        c, s = angle.cos()[:, None], angle.sin()[:, None]
        target = torch.cat((a * c - b * s, b * c + a * s), dim=-1)
        torch.testing.assert_close(buf.float(), target, atol=1e-5, rtol=0.005)


if __name__ == "__main__":
    unittest.main()
