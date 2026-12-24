"""Hybrid FP8 for the unsharded 27-block Qwen vision encoder."""

from functools import cache
from typing import Any, Callable

from . import _check, _require_sm120


@cache
def _kernels() -> tuple[Any, Any]:
    import triton
    import triton.language as tl

    @triton.jit
    def _norm_act_quant(
        X, W, B, Q, S, R, N: tl.constexpr, BLOCK: tl.constexpr, LN: tl.constexpr, EPS: tl.constexpr
    ):
        row = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        idx = row * N + j
        mask = j < N
        x = tl.load(X + idx, mask, 0.0).to(tl.float32)
        if R is not None:
            add = tl.load(R + idx, mask, 0.0).to(tl.float32)
            x = (x + add).to(tl.bfloat16).to(tl.float32)
            tl.store(X + idx, x, mask)
        if LN:
            mu = tl.sum(x, 0) / N
            z = tl.where(mask, x - mu, 0.0)
            inv = tl.rsqrt(tl.sum(z * z, 0) / N + EPS)
            w = tl.load(W + j, mask, 0.0).to(tl.float32)
            b = tl.load(B + j, mask, 0.0).to(tl.float32)
            x = z * inv * w + b
        else:
            a = 0.7978845608028654 * (x + 0.044715 * x * x * x)
            y = tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;",
                constraints="=f,f",
                args=[a],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            x = 0.5 * x * (1.0 + y)
        scale = tl.maximum(tl.max(tl.abs(x), 0), 1.0e-10) / 448.0
        tl.store(Q + idx, x / scale, mask)
        tl.store(S + row, scale)

    @triton.jit
    def _rotate_qk(X, C, S, OUT):
        t = tl.program_id(0)
        j = tl.arange(0, 2048)
        h = j // 64
        d = j % 64
        mask = d < 36
        col = h * 72 + d
        x = tl.load(X + t * 3456 + col, mask, 0.0).to(tl.float32)
        y = tl.load(X + t * 3456 + col + 36, mask, 0.0).to(tl.float32)
        c = tl.load(C + t * 36 + d, mask, 0.0).to(tl.float32)
        s = tl.load(S + t * 36 + d, mask, 0.0).to(tl.float32)
        tl.store(OUT + t * 2304 + col, x * c - y * s, mask)
        tl.store(OUT + t * 2304 + col + 36, y * c + x * s, mask)

    return _norm_act_quant, _rotate_qk


def _linear(module: Any, norm: Any = None, *, gelu: bool = False) -> Callable:
    import torch
    import triton
    from sgl_kernel import fp8_scaled_mm
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    quantize, _ = _kernels()
    w = module.weight.detach().float()
    sw = w.abs().amax(1, keepdim=True).clamp_min_(1e-10) / 448.0
    packed = (w / sw).clamp_(-448, 448).to(torch.float8_e4m3fn).T
    bias = module.bias
    ln = norm is not None
    weight, offset, eps = (norm.weight, norm.bias, norm.eps) if ln else (None, None, 0.0)

    def forward(x: Any, residual: Any = None) -> Any:
        flat = x.view(-1, packed.shape[0])
        if ln or gelu:
            rows, width = flat.shape
            q = torch.empty_like(flat, dtype=torch.float8_e4m3fn)
            sx = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
            quantize[(rows,)](
                flat, weight, offset, q, sx, residual, width, triton.next_power_of_2(width),
                ln, eps, num_warps=4 if ln else 8,
            )
        else:
            q, sx = sglang_per_token_quant_fp8(flat)
        out = fp8_scaled_mm(q, packed, sx, sw, torch.bfloat16, bias)
        return out.view(*x.shape[:-1], packed.shape[1])

    return forward


def _block(block: Any, index: int) -> Callable:
    import torch

    att, mlp = block.attn, block.mlp
    qkv = _linear(att.qkv_proj, block.norm1)
    project = _linear(att.proj)
    up = _linear(mlp.linear_fc1, block.norm2)
    down = _linear(mlp.linear_fc2, gelu=True) if index < 24 else None
    _, rotate = _kernels()
    device = att.qkv_proj.weight.device

    # Carry the MLP delta into the next LayerNorm, updating the residual stream in place.
    def forward(state: Any, cu_seqlens: Any, rotary_pos_emb_cos: Any,
                rotary_pos_emb_sin: Any, forward_metadata: Any) -> Any:
        x, delta = (state, None) if index == 0 else state
        n = x.shape[0]
        cos, sin = rotary_pos_emb_cos, rotary_pos_emb_sin
        if index == 0:
            if not n or x.shape != (n, 1, 1152) or torch.is_grad_enabled():
                raise ValueError("Expected inference with [tokens, 1, 1152] activations")
            _check(x, device, torch.bfloat16, n * 1152)
            for table in (cos, sin):
                if table.shape != (n, 36) or not table.is_floating_point():
                    raise ValueError("Expected [tokens, 36] rotary tables")
                _check(table, device, table.dtype, n * 36)
        z = qkv(x, delta)
        buf = torch.empty((n, 32, 72), device=device, dtype=torch.bfloat16)
        rotate[(n,)](z, cos, sin, buf, num_warps=4)
        q, k = buf.chunk(2, dim=1)
        v = z.view(n, 48, 72)[:, 32:]
        a = att.qkv_backend(q, k, v, cu_seqlens, 1, n, softmax_scale=att.softmax_scale,
                            forward_metadata=forward_metadata)
        h = up(x, project(a.view(n, 1, 1152)))
        delta = down(h) if down else mlp.linear_fc2(mlp.act(h))[0]
        return x.add_(delta) if index == 26 else (x, delta)

    return forward


class HybridFP8VisionSM120:
    # Install only on a fully loaded model, before any graph is captured.
    @staticmethod
    def install(model: Any) -> bool:
        if getattr(model, "_ora_hybrid_fp8", False):
            return False
        if len(model.blocks) != 27 or model.training or model.use_data_parallel:
            raise ValueError("Expected an unsharded 27-block vision model in eval mode")
        first = model.blocks[0].attn.qkv_proj.weight
        _require_sm120(first)
        import torch
        from sglang.srt.layers.attention.vision import VisionFlash4Attention

        for block in model.blocks:
            att, mlp = block.attn, block.mlp
            if (type(att.qkv_backend) is not VisionFlash4Attention or att.tp_size != 1
                    or att.aux_stream is not None):
                raise ValueError("Expected single-stream FA4 vision attention")
            hidden = mlp.linear_fc1.weight.shape[0]
            for mod, shape in ((att.qkv_proj, (3456, 1152)), (att.proj, (1152, 1152)),
                               (mlp.linear_fc1, (hidden, 1152)), (mlp.linear_fc2, (1152, hidden)),
                               (block.norm1, (1152,)), (block.norm2, (1152,))):
                if mod.weight.shape != shape or mod.bias.shape != (shape[0],):
                    raise ValueError("Incompatible vision weight or bias shape")
                for t in (mod.weight, mod.bias):
                    _check(t, first.device, torch.bfloat16, t.numel())
        with torch.cuda.device(first.device), torch.no_grad():
            forwards = [_block(b, i) for i, b in enumerate(model.blocks)]
        for block, forward in zip(model.blocks, forwards, strict=True):
            block.forward = forward
        model._ora_hybrid_fp8 = True
        return True


install_hybrid_fp8_vision = HybridFP8VisionSM120.install
