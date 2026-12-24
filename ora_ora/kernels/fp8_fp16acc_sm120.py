# SPDX-FileCopyrightText: Copyright (c) 2026 Rong Shuo
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Derived from the CUTLASS SM120 block-scaled persistent cooperative GEMM.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""SM120 projections with rowwise FP8 weights or three-term NVFP4."""

from functools import cache
from typing import Any

from . import _check, _require_sm120


def _tile(m: int, n: int, k: int) -> tuple[int, int, int, int, int] | None:
    if k != 4096 or n not in (64, 4096, 10240, 12288) or m not in (16, 32, 64, 128, 917):
        return None
    if n == 64 or (m == 16 and n == 4096):
        return 16, 32, 128, 2, 4
    if m == 917:
        return 64, 128, 64, 4, 4
    if m == 16:
        return 16, 64, 128, 2 if n == 12288 else 4, 4
    if n == 4096 and m <= 64:
        return m // 2, 64, 128, 4, 4
    # Stay within 48 KiB of shared memory on CUDA 13.0, including wide M=128 tiles.
    return 32, 128, 128, 4, 3


@cache
def _fp8_kernels() -> tuple[Any, Any]:
    import triton
    import triton.language as tl

    @triton.jit
    def _split(X, Q, S, M: tl.constexpr, BK: tl.constexpr):
        i = tl.program_id(0)
        k = tl.arange(0, 4096)
        a = tl.load(X + i * 4096 + k).to(tl.float32)
        # Bound the L1 norm of each tile before rounding to protect the half accumulator.
        norms = tl.sum(tl.reshape(tl.abs(a), (4096 // BK, BK)), 1)
        scale = tl.maximum(tl.max(norms, 0) * (1.0 / 120.0), 1.0e-20)
        z = a / scale
        hi = z.to(tl.float8e4nv)
        lo = (z - hi.to(tl.float32)).to(tl.float8e4nv)
        tl.store(Q + i * 4096 + k, hi)
        tl.store(Q + (i + M) * 4096 + k, lo)
        tl.store(S + i, scale)

    @triton.jit
    def _project(Q, W, S, T, Y, M: tl.constexpr, N: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        i = tl.program_id(0) * BM + tl.arange(0, BM)
        j = tl.program_id(1) * BN + tl.arange(0, BN)
        k = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), tl.float32)
        for step in range(4096 // BK):
            p = i[:, None] * 4096 + step * BK + k[None, :]
            h = tl.load(Q + p, i[:, None] < M, 0.0)
            l = tl.load(Q + p + M * 4096, i[:, None] < M, 0.0)
            w = tl.load(W + j[:, None] * 4096 + step * BK + k[None, :])
            lo = tl.dot(l, tl.trans(w), out_dtype=tl.float16)
            both = tl.dot(h, tl.trans(w), lo, out_dtype=tl.float16)
            acc += both.to(tl.float32)
        sx = tl.load(S + i, i < M, 0.0)
        sw = tl.load(T + j)
        tl.store(Y + i[:, None] * N + j[None, :], acc * sx[:, None] * sw[None, :], i[:, None] < M)

    return _split, _project


class DualPassFP8LinearSM120:
    # Keep the existing contiguous [N,4096] E4M3 weights and FP32 row scales.
    def __init__(self, weight: Any, row_scale: Any) -> None:
        _require_sm120(weight)
        import torch

        n, k = weight.shape
        if _tile(16, n, k) is None:
            raise ValueError("Unsupported projection shape")
        _check(weight, weight.device, torch.float8_e4m3fn, n * k)
        _check(row_scale, weight.device, torch.float32, n)
        self.weight, self.row_scale = weight, row_scale

    def __call__(self, x: Any) -> Any:
        import torch

        m, k = x.shape
        n = self.weight.shape[0]
        tile = _tile(m, n, k)
        if tile is None:
            raise ValueError("Unsupported FP8 tile")
        _check(x, self.weight.device, torch.bfloat16, m * k)
        bm, bn, bk, warps, stages = tile
        split, project = _fp8_kernels()
        with torch.cuda.device(x.device):
            q = torch.empty((2 * m, k), device=x.device, dtype=self.weight.dtype)
            s = torch.empty(m, device=x.device, dtype=torch.float32)
            y = x.new_empty((m, n))
            split[(m,)](x, q, s, m, bk, num_warps=4)
            project[((m + bm - 1) // bm, n // bn)](
                q, self.weight, s, self.row_scale, y, m, n, bm, bn, bk, num_warps=warps, num_stages=stages,
            )
        return y


# Return None for dispatch misses so callers can keep the existing serving backend.
def try_fp8_linear(x: Any, weight: Any, row_scale: Any, bias: Any = None) -> Any | None:
    if bias is not None or row_scale is None or not x.is_cuda or x.ndim < 2 or weight.ndim != 2:
        return None
    n, k = weight.shape
    if k != 4096 or x.shape[-1] != k or _tile(x.numel() // k, n, k) is None:
        return None
    import torch

    if (x.dtype != torch.bfloat16 or weight.dtype != torch.float8_e4m3fn
            or row_scale.dtype != torch.float32 or row_scale.numel() != n
            or any(t.device != x.device or not t.is_contiguous() for t in (x, weight, row_scale))
            or torch.cuda.get_device_capability(x.device) != (12, 0)):
        return None
    y = DualPassFP8LinearSM120(weight, row_scale)(x.view(-1, k))
    return y.view(*x.shape[:-1], n)


@cache
def _producer() -> Any:
    import triton
    import triton.language as tl

    @triton.jit
    def _pack(qe, qo):
        packed_u16 = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b8 tmp;
                cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1;
                mov.b16 $0, {tmp, tmp};
            }
            """,
            constraints="=h,f,f",
            args=[qe, qo],
            dtype=tl.uint16,
            is_pure=True,
            pack=1,
        )
        return (packed_u16 & 0xFF).to(tl.uint8)

    @triton.jit
    def _unpack(packed_u8):
        deq_e, deq_o = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b16 h2;
                .reg .b8  b8_lo;
                .reg .b8  b8_hi;
                .reg .b32 f16x2_val;
                .reg .b16 h_lo;
                .reg .b16 h_hi;
                cvt.u16.u8 h2, $2;
                mov.b16 {b8_lo, b8_hi}, h2;
                cvt.rn.f16x2.e2m1x2 f16x2_val, b8_lo;
                mov.b32 {h_lo, h_hi}, f16x2_val;
                cvt.f32.f16 $0, h_lo;
                cvt.f32.f16 $1, h_hi;
            }
            """,
            constraints="=f,=f,h",
            args=[packed_u8.to(tl.uint16)],
            dtype=(tl.float32, tl.float32),
            is_pure=True,
            pack=1,
        )
        return deq_e, deq_o

    @triton.jit
    def _quant(even, odd, gs):
        mx = tl.max(tl.maximum(tl.abs(even), tl.abs(odd)), axis=1)
        sf = (gs * (mx * (1.0 / 6.0))).to(tl.float8e4nv)
        scale = tl.where(sf.to(tl.float32) > 0.0, gs / sf.to(tl.float32), 0.0)
        return _pack(even * scale[:, None], odd * scale[:, None]), sf

    @triton.jit
    def _encode(X, G, Q, S, M):
        row = tl.program_id(0)
        blocks = tl.program_id(1) * 64 + tl.arange(0, 64)
        gs = tl.load(G)
        offsets = blocks[:, None] * 16 + tl.arange(0, 16)[None, :]
        v = tl.load(X + row * 4096 + offsets, row < M, 0.0).to(tl.float32)
        even, odd = tl.split(tl.reshape(v, (64, 8, 2)))
        hi, sh = _quant(even, odd, gs)
        de, do = _unpack(hi)
        scale = sh.to(tl.float32) * (1.0 / gs)
        lo, sl = _quant(even - de * scale[:, None], odd - do * scale[:, None], gs)
        q = Q + row * 4096 + blocks[:, None] * 8 + tl.arange(0, 8)[None, :]
        s = S + (row // 128 * 128 + blocks // 4) * 512 + row % 32 * 16 + row % 128 // 32 * 4 + blocks % 4
        tl.store(q, hi)
        tl.store(q + 2048, lo)
        tl.store(s, sh)
        tl.store(s + 32768, sl)

    return _encode


def _encode_nvfp4(x: Any, scale: Any, rows: int) -> tuple[Any, Any]:
    import torch

    q = torch.empty((rows, 4096), dtype=torch.uint8, device=x.device)
    s = torch.empty(((rows + 127) // 128 * 128, 512), dtype=torch.float8_e4m3fn, device=x.device)
    if rows % 128:
        s.zero_()
    _producer()[(rows, 4)](x, scale, q, s, x.shape[0], num_warps=4)
    return q, s


def _pointers(*addresses: int) -> list[Any]:
    import cutlass as c
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    types = (c.Float4E2M1FN, c.Float4E2M1FN, c.Float8E4M3FN, c.Float8E4M3FN, c.BFloat16, c.Float32)
    return [make_ptr(t, p, cute.AddressSpace.gmem, assumed_align=4 if i == 5 else 16)
            for i, (t, p) in enumerate(zip(types, addresses, strict=True))]


@cache
def _compile(device: Any, n: int) -> Any:
    import cutlass as c
    import cutlass.cute as cute
    import cutlass.torch as ct

    cls, launch = _gemm_definition()
    gemm = cls(c.Float32, 16, (min(n, 128), 128, 128))
    clusters = c.utils.HardwareInfo().get_max_active_clusters(1)
    return cute.compile(launch, gemm, *_pointers(*([0] * 6)), n, c.Int32(256), 8192,
                        c.Int32(256), clusters, ct.default_stream())


def _global_scale(t: Any) -> Any:
    return (2688.0 / t.detach().abs().amax().float().clamp_min(1e-6)).reshape(1)


class SingleGemmThreeTermNVFP4SM120:
    # Pass a finite positive calibrated inverse scale to avoid a reduction at inference.
    def __init__(self, weight: Any, input_scale_inv: Any = None) -> None:
        _require_sm120(weight)
        import torch

        n, k = weight.shape
        if _tile(16, n, k) is None:
            raise ValueError("Unsupported NVFP4 projection shape")
        _check(weight, weight.device, torch.bfloat16, n * k)
        if input_scale_inv is not None:
            _check(input_scale_inv, weight.device, torch.float32, 1)
        with torch.cuda.device(weight.device):
            self.n = n
            self.wg = _global_scale(weight)
            self.weight, self.scales = _encode_nvfp4(weight, self.wg, n)
            self.xg = input_scale_inv.detach().clone() if input_scale_inv is not None else None
            self.alpha = 1 / (self.wg * self.xg) if self.xg is not None else None
            self.gemm = _compile(weight.device, n)

    def __call__(self, x: Any) -> Any:
        import torch
        import cutlass.torch as ct

        m, k = x.shape
        if k != 4096 or not 1 <= m <= 65535:
            raise ValueError("Expected [M,4096] input with 1 <= M <= 65535")
        _check(x, self.weight.device, torch.bfloat16, m * k)
        with torch.cuda.device(x.device):
            pad = (m + 127) // 128 * 128
            xg = self.xg if self.xg is not None else _global_scale(x)
            alpha = self.alpha if self.alpha is not None else 1 / (self.wg * xg)
            q, s = _encode_nvfp4(x, xg, pad)
            y = x.new_empty((m, self.n))
            args = _pointers(*(t.data_ptr() for t in (self.weight, q, self.scales, s, y, alpha)))
            self.gemm(*args, pad, m, ct.current_stream())
        return y


@cache
def _gemm_definition() -> tuple[Any, Any]:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync
    import cutlass.utils as utils
    from cutlass import memory, tensor_utils
    import cutlass.pipeline as pipeline
    import cutlass.utils.hopper_helpers as sm90_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    import cutlass.utils.blackwell_helpers as sm120_utils

    def _pad_weight_tile(ts: tuple[int, int, int]) -> tuple[int, int, int]:
        return (max(ts[0], 128), ts[1], ts[2])

    class _ThreeTermGemm:
        def __init__(
            self,
            acc_dtype,
            sf_vec_size,
            tile_shape_mnk,
        ):
            self.acc_dtype = acc_dtype
            self.sf_vec_size = sf_vec_size
            self.cluster_shape_mnk = (1, 1, 1)
            self.tile_shape_mnk = tuple(tile_shape_mnk)
            self.tiled_mma = None

            self.occupancy = 1
            self.num_mma_warps = 8
            self.tma_load_warp_id = self.num_mma_warps
            self.num_threads_per_warp = 32
            self.threads_per_cta = (self.num_mma_warps + 1) * self.num_threads_per_warp
            self.smem_capacity = memory.get_smem_capacity_in_bytes("sm_120")

            self.ab_stage = None

            self.a_smem_layout_staged = None
            self.b_smem_layout_staged = None

            self.buffer_align_bytes = 1024

            self.load_register_requirement = 40
            self.mma_register_requirement = 232

        def _setup_attributes(self):
            if (
                self.a_dtype != cutlass.Float4E2M1FN
                or self.b_dtype != cutlass.Float4E2M1FN
                or self.sf_dtype != cutlass.Float8E4M3FN
                or self.sf_vec_size != 16
            ):
                raise ValueError("SM120 GEMM requires NVFP4 operands with block size 16")
            mma_op = cute.nvgpu.warp.MmaMXF4NVF4Op(self.a_dtype, self.acc_dtype, self.sf_dtype)
            atom_shape = (4, 2, 1)
            atom_layout = cute.make_layout(atom_shape)
            permutation_mnk = sm120_utils.get_permutation_mnk(
                self.tile_shape_mnk, self.sf_vec_size, False
            )
            self.tiled_mma = cute.make_tiled_mma(mma_op, atom_layout, permutation_mnk=permutation_mnk)

            self.cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)

            sfa_smem_layout_per_stage = blockscaled_utils.sm120_make_smem_layout_sfa(
                self.tiled_mma,
                _pad_weight_tile(self.tile_shape_mnk),
                self.sf_vec_size,
                1,
            )

            sfb_smem_layout_per_stage = blockscaled_utils.sm120_make_smem_layout_sfb(
                self.tiled_mma,
                self.tile_shape_mnk,
                self.sf_vec_size,
                1,
            )

            self.ab_stage = self._compute_stages(
                self.tile_shape_mnk,
                self.a_dtype,
                self.b_dtype,
                self.sf_dtype,
                sfa_smem_layout_per_stage,
                sfb_smem_layout_per_stage,
                self.smem_capacity,
                self.occupancy,
            )

            (
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.sfa_smem_layout_staged,
                self.sfb_smem_layout_staged,
            ) = self._make_smem_layouts(
                self.tile_shape_mnk,
                self.a_dtype,
                self.a_layout,
                self.b_dtype,
                self.b_layout,
                self.ab_stage,
                self.sf_vec_size,
                self.tiled_mma,
            )

        @cute.jit
        def __call__(
            self,
            a: cute.Tensor,
            b: cute.Tensor,
            sfa: cute.Tensor,
            sfb: cute.Tensor,
            d: cute.Tensor,
            alpha: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            stream: cuda.CUstream,
        ):
            self.a_dtype = a.element_type
            self.b_dtype = b.element_type
            self.c_dtype = d.element_type
            self.sf_dtype = sfa.element_type

            self.a_layout = tensor_utils.LayoutEnum.from_tensor(a)
            self.b_layout = tensor_utils.LayoutEnum.from_tensor(b)

            self._setup_attributes()

            self.sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec_size)
            sfa_tensor = cute.make_tensor(sfa.iterator, self.sfa_layout)

            self.sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(b.shape, self.sf_vec_size)
            sfb_tensor = cute.make_tensor(sfb.iterator, self.sfb_layout)

            tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(
                a,
                self.a_smem_layout_staged,
                (self.tile_shape_mnk[0], self.tile_shape_mnk[2]),
                1,
            )

            tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(
                b,
                self.b_smem_layout_staged,
                (self.tile_shape_mnk[1], self.tile_shape_mnk[2]),
                1,
            )

            tma_atom_sfa, tma_tensor_sfa = self._make_tma_atoms_and_tensors(
                sfa_tensor,
                self.sfa_smem_layout_staged,
                (max(self.tile_shape_mnk[0], 128), self.tile_shape_mnk[2]),
                1,
                internal_type=cutlass.Int16,
            )

            tma_atom_sfb, tma_tensor_sfb = self._make_tma_atoms_and_tensors(
                sfb_tensor,
                self.sfb_smem_layout_staged,
                (max(self.tile_shape_mnk[1], 128), self.tile_shape_mnk[2]),
                1,
                internal_type=cutlass.Int16,
            )

            tile_sched_params, grid = self._compute_grid(
                (d.shape[1], b.shape[0], d.shape[2]),
                self.tile_shape_mnk,
                max_active_clusters,
            )

            @cute.struct
            class SharedStorage:
                mainloop_pipeline_array_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.ab_stage * 2
                ]
                sA: cute.struct.Align[
                    cute.struct.MemRange[
                        self.a_dtype, cute.cosize(self.a_smem_layout_staged)
                    ],
                    self.buffer_align_bytes,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[
                        self.b_dtype, cute.cosize(self.b_smem_layout_staged)
                    ],
                    self.buffer_align_bytes,
                ]
                sSFA: cute.struct.Align[
                    cute.struct.MemRange[
                        self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)
                    ],
                    self.buffer_align_bytes,
                ]
                sSFB: cute.struct.Align[
                    cute.struct.MemRange[
                        self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)
                    ],
                    self.buffer_align_bytes,
                ]

            self.shared_storage = SharedStorage

            self.kernel(
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_sfa,
                tma_tensor_sfa,
                tma_atom_sfb,
                tma_tensor_sfb,
                d,
                alpha,
                self.tiled_mma,
                self.cta_layout_mnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.sfa_smem_layout_staged,
                self.sfb_smem_layout_staged,
                tile_sched_params,
            ).launch(
                grid=grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=[1, 1, 1],
                stream=stream,
            )
            return

        @cute.kernel
        def kernel(
            self,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            tma_atom_sfa: cute.CopyAtom,
            mSFA_mkl: cute.Tensor,
            tma_atom_sfb: cute.CopyAtom,
            mSFB_nkl: cute.Tensor,
            mD_nml: cute.Tensor,
            mAlpha: cute.Tensor,
            tiled_mma: cute.TiledMma,
            cta_layout_mnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            sfa_smem_layout_staged: cute.Layout,
            sfb_smem_layout_staged: cute.Layout,
            tile_sched_params: utils.PersistentTileSchedulerParams,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.warp_idx()
            warp_idx = cute.arch.make_warp_uniform(warp_idx)

            if warp_idx == 0:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_sfa)
                cpasync.prefetch_descriptor(tma_atom_sfb)

            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)

            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
            sfa_smem_layout = cute.slice_(sfa_smem_layout_staged, (None, None, 0))
            sfb_smem_layout = cute.slice_(sfb_smem_layout_staged, (None, None, 0))
            tma_copy_bytes = (
                cute.size_in_bytes(self.a_dtype, a_smem_layout)
                + cute.size_in_bytes(self.b_dtype, b_smem_layout)
                + cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
                + cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
            )

            smem = memory.SmemAllocator()
            storage = smem.allocate(self.shared_storage)

            mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()

            mainloop_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_mma_warps
            )

            cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
            mainloop_pipeline = pipeline.PipelineTmaAsync.create(
                num_stages=self.ab_stage,
                producer_group=mainloop_pipeline_producer_group,
                consumer_group=mainloop_pipeline_consumer_group,
                tx_count=tma_copy_bytes,
                barrier_storage=mainloop_pipeline_array_ptr,
                cta_layout_vmnk=cta_layout_vmnk,
            )

            if cute.size(self.cluster_shape_mnk) > 1:
                cute.arch.cluster_arrive_relaxed()

            sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
            sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
            sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
            sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

            gA_mkl = cute.local_tile(
                mA_mkl,
                cute.slice_(self.tile_shape_mnk, (None, 0, None)),
                (None, None, None),
            )

            gB_nkl = cute.local_tile(
                mB_nkl,
                cute.slice_(self.tile_shape_mnk, (0, None, None)),
                (None, None, None),
            )

            gSFA_mkl = cute.local_tile(
                mSFA_mkl,
                cute.slice_(_pad_weight_tile(self.tile_shape_mnk), (None, 0, None)),
                (None, None, None),
            )

            gSFB_nkl = cute.local_tile(
                mSFB_nkl,
                cute.slice_(self.tile_shape_mnk, (0, None, None)),
                (None, None, None),
            )

            thr_mma = tiled_mma.get_slice(tidx)

            a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
            a_cta_crd = cluster_coord_mnk[1]
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                a_cta_crd,
                a_cta_layout,
                cute.group_modes(sA, 0, 2),
                cute.group_modes(gA_mkl, 0, 2),
            )

            b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
            b_cta_crd = cluster_coord_mnk[0]
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                b_cta_crd,
                b_cta_layout,
                cute.group_modes(sB, 0, 2),
                cute.group_modes(gB_nkl, 0, 2),
            )

            tAsSFA, tAgSFA = cpasync.tma_partition(
                tma_atom_sfa,
                a_cta_crd,
                a_cta_layout,
                cute.group_modes(sSFA, 0, 2),
                cute.group_modes(gSFA_mkl, 0, 2),
            )
            tAsSFA = cute.filter_zeros(tAsSFA)
            tAgSFA = cute.filter_zeros(tAgSFA)

            tBsSFB, tBgSFB = cpasync.tma_partition(
                tma_atom_sfb,
                b_cta_crd,
                b_cta_layout,
                cute.group_modes(sSFB, 0, 2),
                cute.group_modes(gSFB_nkl, 0, 2),
            )
            tBsSFB = cute.filter_zeros(tBsSFB)
            tBgSFB = cute.filter_zeros(tBgSFB)

            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)

            tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            tCrSFA = sm120_utils.partition_fragment_SFA(sSFA[None, None, 0], thr_mma, tidx)
            tCrSFB_full = sm120_utils.partition_fragment_SFB(sSFB[None, None, 0], thr_mma, tidx)
            tCrSFA = cute.group_modes(tCrSFA, 2, cute.rank(tCrSFA))
            tCrSFB_full = cute.group_modes(tCrSFB_full, 2, cute.rank(tCrSFB_full))
            _sfa_tiles_per_block = max(128, self.tile_shape_mnk[0]) // self.tile_shape_mnk[0]

            cC = cute.make_identity_tensor((self.tile_shape_mnk[0], self.tile_shape_mnk[1]))
            tCcC = thr_mma.partition_C(cC)
            accumulators = cute.make_rmem_tensor(tCcC.shape, self.acc_dtype)

            if cute.size(self.cluster_shape_mnk) > 1:
                cute.arch.cluster_wait()
            else:
                cute.arch.sync_threads()

            # Descriptors span 2K. Both pipeline roles must advance over 3K.
            k_tile_cnt = cute.size(gB_nkl, mode=[3]) // 2 * 3
            k_base_tile_cnt = cute.size(gA_mkl, mode=[3])

            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            mainloop_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.ab_stage
            )
            mainloop_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )

            # Eight warps consume tiles while the last warp issues TMA loads.
            if warp_idx < self.num_mma_warps:
                cute.arch.setmaxregister_increase(self.mma_register_requirement)

                num_k_blocks = cute.size(tCrA, mode=[2])

                atom_copy_ldmatrix_A = cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(
                        transpose=self.a_layout.is_m_major_a(),
                        num_matrices=4,
                    ),
                    self.a_dtype,
                )
                atom_copy_ldmatrix_B = cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(
                        transpose=self.b_layout.is_n_major_b(),
                        num_matrices=4,
                    ),
                    self.b_dtype,
                )
                smem_tiled_copy_A = cute.make_tiled_copy_A(atom_copy_ldmatrix_A, tiled_mma)
                smem_tiled_copy_B = cute.make_tiled_copy_B(atom_copy_ldmatrix_B, tiled_mma)

                atom_copy_ldmatrix_SF = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.sf_dtype)
                smem_tiled_copy_SFA = cute.make_tiled_copy(
                    atom_copy_ldmatrix_SF,
                    sm120_utils.get_layoutSFA_TV(tiled_mma),
                    (
                        cute.size(tiled_mma.permutation_mnk[0]),
                        cute.size(tiled_mma.permutation_mnk[2]),
                    ),
                )
                smem_tiled_copy_SFB = cute.make_tiled_copy(
                    atom_copy_ldmatrix_SF,
                    sm120_utils.get_layoutSFB_TV(tiled_mma),
                    (
                        cute.size(tiled_mma.permutation_mnk[1]),
                        cute.size(tiled_mma.permutation_mnk[2]),
                    ),
                )

                thr_copy_ldmatrix_A = smem_tiled_copy_A.get_slice(tidx)
                thr_copy_ldmatrix_B = smem_tiled_copy_B.get_slice(tidx)
                tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)
                tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)
                tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB)
                tCrB_copy_view = thr_copy_ldmatrix_B.retile(tCrB)

                thr_copy_ldmatrix_SFA = smem_tiled_copy_SFA.get_slice(tidx)
                thr_copy_ldmatrix_SFB = smem_tiled_copy_SFB.get_slice(tidx)
                tCsSFA_copy_view = thr_copy_ldmatrix_SFA.partition_S(sSFA)
                tCrSFA_copy_view = thr_copy_ldmatrix_SFA.retile(tCrSFA)
                tCsSFB_copy_view_full = thr_copy_ldmatrix_SFB.partition_S(sSFB)
                tCrSFB_copy_view_full = thr_copy_ldmatrix_SFB.retile(tCrSFB_full)

                while work_tile.is_valid_tile:
                    tile_coord_mnl = work_tile.tile_idx
                    tCrSFB_tile = tCrSFB_full
                    tCsSFB_tile_copy_view = tCsSFB_copy_view_full
                    tCrSFB_tile_copy_view = tCrSFB_copy_view_full

                    if cutlass.const_expr(_sfa_tiles_per_block > 1):
                        _offm = tile_coord_mnl[0] % _sfa_tiles_per_block
                        _sSFA_tile = cute.local_tile(
                            sSFA, cute.slice_(self.tile_shape_mnk, (None, 0, None)),
                            (_offm, 0, None))
                        tCrSFA_tile = sm120_utils.partition_fragment_SFA(
                            _sSFA_tile[None, None, 0], thr_mma, tidx)
                        if cutlass.const_expr(cute.rank(tCrSFA_tile) > 2):
                            tCrSFA_tile = cute.group_modes(tCrSFA_tile, 2, cute.rank(tCrSFA_tile))
                        tCsSFA_tile_copy_view = thr_copy_ldmatrix_SFA.partition_S(_sSFA_tile)
                        tCrSFA_tile_copy_view = thr_copy_ldmatrix_SFA.retile(tCrSFA_tile)
                    else:
                        tCrSFA_tile = tCrSFA
                        tCsSFA_tile_copy_view = tCsSFA_copy_view
                        tCrSFA_tile_copy_view = tCrSFA_copy_view
                    accumulators.fill(0.0)

                    mainloop_consumer_state.reset_count()

                    peek_ab_full_status = cutlass.Boolean(1)
                    if mainloop_consumer_state.count < k_tile_cnt:
                        peek_ab_full_status = mainloop_pipeline.consumer_try_wait(
                            mainloop_consumer_state
                        )

                    mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_ab_full_status)

                    tCsA_p = tCsA_copy_view[None, None, None, mainloop_consumer_state.index]
                    tCsB_p = tCsB_copy_view[None, None, None, mainloop_consumer_state.index]
                    tCsSFA_p = tCsSFA_tile_copy_view[None, None, None, mainloop_consumer_state.index]
                    tCsSFB_p = tCsSFB_tile_copy_view[None, None, None, mainloop_consumer_state.index]
                    cute.copy(smem_tiled_copy_A, tCsA_p[None, None, 0], tCrA_copy_view[None, None, 0])
                    cute.copy(smem_tiled_copy_B, tCsB_p[None, None, 0], tCrB_copy_view[None, None, 0])

                    tCsSFA_p_filtered = cute.filter_zeros(tCsSFA_p)
                    tCsSFB_p_filtered = cute.filter_zeros(tCsSFB_p)
                    tCrSFA_copy_view_filtered = cute.filter_zeros(tCrSFA_tile_copy_view)
                    tCrSFB_copy_view_filtered = cute.filter_zeros(tCrSFB_tile_copy_view)

                    cute.copy(
                        smem_tiled_copy_SFA,
                        tCsSFA_p_filtered[None, None, 0],
                        tCrSFA_copy_view_filtered[None, None, 0],
                    )
                    cute.copy(
                        smem_tiled_copy_SFB,
                        tCsSFB_p_filtered[None, None, 0],
                        tCrSFB_copy_view_filtered[None, None, 0],
                    )

                    for k_tile in range(0, k_tile_cnt - 1, 1, unroll=1):
                        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                            k_block_next = 0 if k_block_idx + 1 == num_k_blocks else k_block_idx + 1

                            if k_block_idx == num_k_blocks - 1:
                                mainloop_pipeline.consumer_release(mainloop_consumer_state)
                                mainloop_consumer_state.advance()

                                peek_ab_full_status = cutlass.Boolean(1)
                                peek_ab_full_status = mainloop_pipeline.consumer_try_wait(
                                    mainloop_consumer_state
                                )

                                tCsA_p = tCsA_copy_view[None, None, None, mainloop_consumer_state.index]
                                tCsB_p = tCsB_copy_view[None, None, None, mainloop_consumer_state.index]
                                tCsSFA_p = tCsSFA_tile_copy_view[
                                    None, None, None, mainloop_consumer_state.index
                                ]
                                tCsSFB_p = tCsSFB_tile_copy_view[
                                    None, None, None, mainloop_consumer_state.index
                                ]
                                mainloop_pipeline.consumer_wait(
                                    mainloop_consumer_state, peek_ab_full_status
                                )

                            cute.gemm(
                                tiled_mma,
                                accumulators,
                                [
                                    tCrA[None, None, k_block_idx],
                                    tCrSFA_tile[None, None, k_block_idx],
                                ],
                                [
                                    tCrB[None, None, k_block_idx],
                                    tCrSFB_tile[None, None, k_block_idx],
                                ],
                                accumulators,
                            )
                            cute.copy(
                                smem_tiled_copy_A,
                                tCsA_p[None, None, k_block_next],
                                tCrA_copy_view[None, None, k_block_next],
                            )
                            cute.copy(
                                smem_tiled_copy_B,
                                tCsB_p[None, None, k_block_next],
                                tCrB_copy_view[None, None, k_block_next],
                            )

                            tCsSFA_p_filtered = cute.filter_zeros(tCsSFA_p)
                            tCsSFB_p_filtered = cute.filter_zeros(tCsSFB_p)
                            tCrSFA_copy_view_filtered = cute.filter_zeros(tCrSFA_tile_copy_view)
                            tCrSFB_copy_view_filtered = cute.filter_zeros(tCrSFB_tile_copy_view)
                            cute.copy(
                                smem_tiled_copy_SFA,
                                tCsSFA_p_filtered[None, None, k_block_next],
                                tCrSFA_copy_view_filtered[None, None, k_block_next],
                            )
                            cute.copy(
                                smem_tiled_copy_SFB,
                                tCsSFB_p_filtered[None, None, k_block_next],
                                tCrSFB_copy_view_filtered[None, None, k_block_next],
                            )

                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_next = 0 if k_block_idx + 1 == num_k_blocks else k_block_idx + 1

                        if k_block_idx == num_k_blocks - 1:
                            cute.arch.fence_proxy("async.shared", space="cta")
                            mainloop_pipeline.consumer_release(mainloop_consumer_state)
                            mainloop_consumer_state.advance()

                        if k_block_next > 0:
                            cute.copy(
                                smem_tiled_copy_A,
                                tCsA_p[None, None, k_block_next],
                                tCrA_copy_view[None, None, k_block_next],
                            )
                            cute.copy(
                                smem_tiled_copy_B,
                                tCsB_p[None, None, k_block_next],
                                tCrB_copy_view[None, None, k_block_next],
                            )
                            tCsSFA_p_filtered = cute.filter_zeros(tCsSFA_p)
                            tCsSFB_p_filtered = cute.filter_zeros(tCsSFB_p)
                            tCrSFA_copy_view_filtered = cute.filter_zeros(tCrSFA_tile_copy_view)
                            tCrSFB_copy_view_filtered = cute.filter_zeros(tCrSFB_tile_copy_view)
                            cute.copy(
                                smem_tiled_copy_SFA,
                                tCsSFA_p_filtered[None, None, k_block_next],
                                tCrSFA_copy_view_filtered[None, None, k_block_next],
                            )
                            cute.copy(
                                smem_tiled_copy_SFB,
                                tCsSFB_p_filtered[None, None, k_block_next],
                                tCrSFB_copy_view_filtered[None, None, k_block_next],
                            )

                        cute.gemm(
                            tiled_mma,
                            accumulators,
                            [
                                tCrA[None, None, k_block_idx],
                                tCrSFA_tile[None, None, k_block_idx],
                            ],
                            [
                                tCrB[None, None, k_block_idx],
                                tCrSFB_tile[None, None, k_block_idx],
                            ],
                            accumulators,
                        )

                    _m_lim = mD_nml.shape[1]
                    _tok_lim = mD_nml.shape[0]
                    _m_base = tile_coord_mnl[0] * self.tile_shape_mnk[0]
                    _n_base = tile_coord_mnl[1] * self.tile_shape_mnk[1]
                    _l_crd = tile_coord_mnl[2]

                    _alpha = mAlpha[0]
                    _nacc = cute.size(accumulators)
                    for _e in cutlass.range_constexpr(_nacc):
                        _crd = tCcC[_e]
                        _gm = _m_base + _crd[0]
                        _tok = _n_base + _crd[1]
                        if cute.elem_less((_gm, _tok), (_m_lim, _tok_lim)):
                            _v = accumulators[_e] * _alpha
                            mD_nml[(_tok, _gm, _l_crd)] = _v.to(self.c_dtype)

                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()

            elif warp_idx == self.tma_load_warp_id:
                cute.arch.setmaxregister_decrease(self.load_register_requirement)

                while work_tile.is_valid_tile:
                    tile_coord_mnl = work_tile.tile_idx
                    tAgA_mkl = tAgA[(None, tile_coord_mnl[0], None, tile_coord_mnl[2])]
                    tBgB_nkl = tBgB[(None, tile_coord_mnl[1], None, tile_coord_mnl[2])]
                    _ratio_m = max(1, 128 // self.tile_shape_mnk[0])
                    tAgSFA_mkl = tAgSFA[(None, tile_coord_mnl[0] // _ratio_m, None, tile_coord_mnl[2])]
                    _ratio = max(1, 128 // self.tile_shape_mnk[1])
                    tBgSFB_nkl = tBgSFB[(None, tile_coord_mnl[1] // _ratio, None, tile_coord_mnl[2])]

                    mainloop_producer_state.reset_count()

                    for k_tile in range(0, k_tile_cnt, 1, unroll=1):
                        mainloop_pipeline.producer_acquire(mainloop_producer_state)

                        # Read (Wh, Xh), (Wh, Xl), (Wl, Xh) from two contiguous K segments.
                        _step = mainloop_producer_state.count
                        _half = k_base_tile_cnt // 2
                        _a_k = cutlass.Int32(_step if _step < _half else _step - _half)
                        _b_k = cutlass.Int32(_step if _step < 2 * _half else _step - 2 * _half)
                        tAgA_k = tAgA_mkl[(None, _a_k)]
                        tAsA_pipe = tAsA[(None, mainloop_producer_state.index)]

                        tBgB_k = tBgB_nkl[(None, _b_k)]
                        tBsB_pipe = tBsB[(None, mainloop_producer_state.index)]

                        tAgSFA_k = tAgSFA_mkl[(None, _a_k)]
                        tAsSFA_pipe = tAsSFA[(None, mainloop_producer_state.index)]

                        tBgSFB_k = tBgSFB_nkl[(None, _b_k)]
                        tBsSFB_pipe = tBsSFB[(None, mainloop_producer_state.index)]

                        cute.copy(
                            tma_atom_a,
                            tAgA_k,
                            tAsA_pipe,
                            tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                                mainloop_producer_state
                            ),
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB_k,
                            tBsB_pipe,
                            tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                                mainloop_producer_state
                            ),
                        )
                        cute.copy(
                            tma_atom_sfa,
                            tAgSFA_k,
                            tAsSFA_pipe,
                            tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                                mainloop_producer_state
                            ),
                        )
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB_k,
                            tBsSFB_pipe,
                            tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                                mainloop_producer_state
                            ),
                        )

                        mainloop_pipeline.producer_commit(mainloop_producer_state)
                        mainloop_producer_state.advance()

                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()

                mainloop_pipeline.producer_tail(mainloop_producer_state)
            return

        @staticmethod
        def _compute_stages(
            tile_shape_mnk: tuple[int, int, int],
            a_dtype: type[cutlass.Numeric],
            b_dtype: type[cutlass.Numeric],
            sf_dtype: type[cutlass.Numeric],
            sfa_smem_layout: cute.Layout,
            sfb_smem_layout: cute.Layout,
            smem_capacity: int,
            occupancy: int,
        ) -> int:
            a_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
            b_shape = cute.slice_(tile_shape_mnk, (0, None, None))
            ab_bytes_per_stage = (
                cute.size(a_shape) * a_dtype.width // 8
                + cute.size(b_shape) * b_dtype.width // 8
            )
            sf_bytes_per_stage = (
                cute.size(cute.filter_zeros(sfa_smem_layout).shape) * sf_dtype.width // 8
                + cute.size(cute.filter_zeros(sfb_smem_layout).shape) * sf_dtype.width // 8
            )
            mbar_helpers_bytes = 1024

            ab_stage = (
                (smem_capacity - occupancy * 1024) // occupancy
                - mbar_helpers_bytes
            ) // (ab_bytes_per_stage + sf_bytes_per_stage)
            return ab_stage

        @staticmethod
        def _make_smem_layouts(
            tile_shape_mnk: tuple[int, int, int],
            a_dtype: type[cutlass.Numeric],
            a_layout: cute.Layout,
            b_dtype: type[cutlass.Numeric],
            b_layout: cute.Layout,
            ab_stage: int,
            sf_vec_size: int,
            tiled_mma: cute.TiledMma,
        ) -> tuple[cute.ComposedLayout, cute.ComposedLayout, cute.Layout, cute.Layout]:
            a_smem_shape = cute.slice_(tile_shape_mnk, (None, 0, None))

            a_is_k_major = a_layout.is_k_major_a()
            b_is_k_major = b_layout.is_k_major_b()
            a_major_mode_size = tile_shape_mnk[2 if a_is_k_major else 0]

            a_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
                sm90_utils.get_smem_layout_atom(
                    a_layout,
                    a_dtype,
                    a_major_mode_size,
                ),
                a_dtype,
            )
            a_smem_layout_staged = cute.tile_to_shape(
                a_smem_layout_atom,
                cute.append(a_smem_shape, ab_stage),
                order=(0, 1, 2) if a_is_k_major else (1, 0, 2),
            )

            b_smem_shape = cute.slice_(tile_shape_mnk, (0, None, None))

            b_major_mode_size = tile_shape_mnk[2 if b_is_k_major else 1]
            b_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
                sm90_utils.get_smem_layout_atom(
                    b_layout,
                    b_dtype,
                    b_major_mode_size,
                ),
                b_dtype,
            )
            b_smem_layout_staged = cute.tile_to_shape(
                b_smem_layout_atom,
                cute.append(b_smem_shape, ab_stage),
                order=(0, 1, 2) if b_is_k_major else (1, 0, 2),
            )

            sfa_smem_layout_staged = blockscaled_utils.sm120_make_smem_layout_sfa(
                tiled_mma,
                _pad_weight_tile(tile_shape_mnk),
                sf_vec_size,
                ab_stage,
            )

            sfb_smem_layout_staged = blockscaled_utils.sm120_make_smem_layout_sfb(
                tiled_mma,
                tile_shape_mnk,
                sf_vec_size,
                ab_stage,
            )

            return (
                a_smem_layout_staged,
                b_smem_layout_staged,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
            )

        @staticmethod
        def _compute_grid(
            problem_mnl: tuple,
            tile_shape_mnk: tuple[int, int, int],
            max_active_clusters: cutlass.Constexpr,
        ) -> tuple[Any, tuple[int, int, int]]:
            num_ctas_mnl = (
                cute.ceil_div(problem_mnl[0], tile_shape_mnk[0]),
                cute.ceil_div(problem_mnl[1], tile_shape_mnk[1]),
                problem_mnl[2],
            )
            cluster_shape_mnl = (1, 1, 1)
            tile_sched_params = utils.PersistentTileSchedulerParams(num_ctas_mnl, cluster_shape_mnl)
            grid = utils.StaticPersistentTileScheduler.get_grid_shape(
                tile_sched_params, max_active_clusters
            )
            return tile_sched_params, grid

        @staticmethod
        def _make_tma_atoms_and_tensors(
            tensor: cute.Tensor,
            smem_layout_staged: cute.ComposedLayout,
            smem_tile: tuple[int, int],
            mcast_dim: int,
            internal_type: type[cutlass.Numeric] | None = None,
        ) -> tuple[cute.CopyAtom, cute.Tensor]:
            op = (
                cpasync.CopyBulkTensorTileG2SOp()
                if mcast_dim == 1
                else cpasync.CopyBulkTensorTileG2SMulticastOp()
            )

            smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
            tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
                op,
                tensor,
                smem_layout,
                smem_tile,
                num_multicast=mcast_dim,
                internal_type=internal_type,
            )

            return tma_atom, tma_tensor

    @cute.jit
    def _launch(
        gemm: cutlass.Constexpr,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        d_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        m: cutlass.Constexpr,
        n: cutlass.Int32,
        k: cutlass.Constexpr,
        d_rows: cutlass.Int32,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        mA = cute.make_tensor(a_ptr, cute.make_layout((m, k, 1), stride=(k, 1, m * k)))
        mB = cute.make_tensor(b_ptr, cute.make_layout((n, k, 1), stride=(k, 1, n * k)))

        mSFA = cute.make_tensor(sfa_ptr, cute.make_layout((m, k // 16, 1)))
        mSFB = cute.make_tensor(sfb_ptr, cute.make_layout((n, k // 16, 1)))
        mD = cute.make_tensor(d_ptr, cute.make_layout((d_rows, m, 1), stride=(m, 1, d_rows * m)))
        mAlpha = cute.make_tensor(alpha_ptr, cute.make_layout((1,)))
        gemm(mA, mB, mSFA, mSFB, mD, mAlpha, max_active_clusters, stream)

    return _ThreeTermGemm, _launch
