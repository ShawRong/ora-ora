"""BF16 residual RMSNorm and SiLU with optional NVFP4 output on SM120a."""

import ctypes as ct
from functools import cache
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from . import _check, _require_sm120

_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
using B = __nv_bfloat16;
using U = unsigned char;
struct alignas(16) Vec { B x[8]; };

__device__ float inv(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ unsigned pack(float *x) {
    unsigned q;
    asm("{ .reg .b8 p<4>;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p0,%2,%1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p1,%4,%3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p2,%6,%5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 p3,%8,%7;\n"
        "mov.b32 %0,{p0,p1,p2,p3}; }"
        : "=r"(q) : "f"(x[0]),"f"(x[1]),"f"(x[2]),"f"(x[3]),
                    "f"(x[4]),"f"(x[5]),"f"(x[6]),"f"(x[7]));
    return q;
}

// Four adjacent scales for each row inside a 128x4 tile.
template<int H>
__device__ int swizzle(int m,int b) {
    return (m/128*(H/64)+b/4)*512+(m%32)*16+(m%128/32)*4+b%4;
}

template<int H>
__device__ void encode(Vec v,float global,int row,int col,unsigned *q,U *s) {
    float mx=0, t[8];
    #pragma unroll
    for(int i=0;i<8;i++) {
        t[i]=float(v.x[i]);
        mx=fmaxf(mx,fabsf(t[i]));
    }
    mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
    __nv_fp8_e4m3 sf(global*(mx*inv(6.f)));
    unsigned b=sf.__x;
    b|=__shfl_down_sync(0xffffffff,b,2)<<8;
    b|=__shfl_down_sync(0xffffffff,b,4)<<16;
    if(!(col&7)) *reinterpret_cast<unsigned*>(s+swizzle<H>(row,col/2))=b;
    float scale=mx ? inv(float(sf)*inv(global)) : 0.f;
    #pragma unroll
    for(int i=0;i<8;i++) t[i]*=scale;
    q[row*(H/8)+col]=pack(t);
}

// Extra CTAs own only invalid rows of the final SF tile.
template<int H,int N>
__device__ void pad(int block,int m,U *s) {
    int idx=block*N+threadIdx.x;
    int row=m+idx/(H/64);
    if(row<(m+127)/128*128)
        *reinterpret_cast<unsigned*>(s+swizzle<H>(row,4*(idx%(H/64))))=0;
}

template<int N>
__global__ void awq(const Vec *x,const Vec *w,const float *g,unsigned *q,U *s,int m) {
    constexpr int H=12288, K=H/8;
    int block=blockIdx.x, row=block/(K/N), col=block%(K/N)*N+threadIdx.x;
    if(row>=m) return pad<H,N>(block-m*(K/N),m,s);
    Vec a=x[row*2*K+col], u=x[row*2*K+col+K], weight=w[col], h;
    #pragma unroll
    for(int i=0;i<8;i++) {
        float f=float(a.x[i]);
        B silu=B(f/(1.f+expf(-f))*float(u.x[i]));
        h.x[i]=silu*weight.x[i];
    }
    encode<H>(h,*g,row,col,q,s);
}

// Replicate the installed SGLang/CuTe 64-thread reduction tree.
template<bool Q>
__global__ void norm64(const Vec *x,const Vec *r,const Vec *w,const float *g,
                       unsigned *q,U *s,Vec *y,Vec *res,int m,float eps) {
    int row=blockIdx.x,t=threadIdx.x;
    if(row>=m) return pad<4096,64>(row-m,m,s);
    // Issue all independent loads before any potentially aliasing store.
    Vec xx[8], rr[8], weights[8];
    const float global=Q ? *g : 0.f;
    {
        #pragma unroll
        for(int j=0;j<8;j++) {
            weights[j]=w[j*64+t];
            xx[j]=x[row*512+j*64+t];
            rr[j]=r[row*512+j*64+t];
        }
    }
    float z[8][8],sum=0;
    #pragma unroll
    for(int j=0;j<8;j++) {
        int col=j*64+t, idx=row*512+col;
        Vec a=xx[j], b=rr[j];
        #pragma unroll
        for(int i=0;i<8;i++) {
            float f=float(a.x[i])+float(b.x[i]);
            z[j][i]=f;
            sum=fmaf(f,f,sum);
            b.x[i]=B(f);
        }
        res[idx]=b;
    }
    #pragma unroll
    for(int i=1;i<32;i*=2) sum+=__shfl_xor_sync(0xffffffff,sum,i);
    __shared__ float part[2];
    if(!(t%32)) part[t/32]=sum;
    __syncthreads();
    float rms=rsqrtf((part[0]+part[1])*(1.f/4096)+eps);
    #pragma unroll
    for(int j=0;j<8;j++) {
        int col=j*64+t;
        Vec h;
        #pragma unroll
        for(int i=0;i<8;i++) h.x[i]=B(z[j][i]*rms*(1.f+float(weights[j].x[i])));
        if(Q) encode<4096>(h,global,row,col,q,s);
        else y[row*512+col]=h;
    }
}

extern "C" int run(int op,int m,float eps,cudaStream_t stream,const Vec *x,const Vec *r,
                   const Vec *w,const float *g,unsigned *q,U *s,Vec *y,Vec *res) {
    int tail=(128-m%128)%128;
    if(op==2) {
        if(m<16) awq<64><<<m*24+tail*3,64,0,stream>>>(x,w,g,q,s,m);
        else awq<256><<<m*6+(tail*192+255)/256,256,0,stream>>>(x,w,g,q,s,m);
    } else if(op==0)
        norm64<true><<<m+tail,64,0,stream>>>(x,r,w,g,q,s,y,res,m,eps);
    else
        norm64<false><<<m,64,0,stream>>>(x,r,w,g,q,s,y,res,m,eps);
    return cudaGetLastError();
}
"""


@cache
def _library() -> ct.CDLL:
    home = os.environ.get("CUDA_HOME")
    nvcc = Path(home) / "bin/nvcc" if home else shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).is_file():
        raise RuntimeError("SM120a requires nvcc. Set CUDA_HOME or add nvcc to PATH")
    with tempfile.TemporaryDirectory() as tmp:
        cu = Path(tmp) / "norm_quant.cu"
        so = cu.with_suffix(".so")
        cu.write_text(_SRC)
        subprocess.run([nvcc, "-gencode=arch=compute_120a,code=sm_120a", "-O3", "--use_fast_math", "-lineinfo",
                        "--shared", "-Xcompiler=-fPIC", cu, "-o", so], check=True)
        lib = ct.CDLL(str(so))
    lib.run.argtypes = [ct.c_int, ct.c_int, ct.c_float] + [ct.c_void_p] * 9
    lib.run.restype = ct.c_int
    return lib


def _launch(op: int, x: Any, residual: Any, weight: Any, scale: Any, eps: float,
            out: tuple[Any, ...] | None) -> tuple[Any, ...]:
    _require_sm120(x)
    import torch

    m, width = x.shape
    h = 12288 if op == 2 else 4096
    device, bf, u8 = x.device, torch.bfloat16, torch.uint8
    if not 1 <= m <= 65535 or width != (24576 if op == 2 else h):
        raise ValueError("Expected [M,4096] norm or [M,24576] gate/up with 1 <= M <= 65535")
    _check(x, device, bf, m * width, 16)
    _check(weight, device, bf, h, 16)
    if op != 2:
        if residual.shape != x.shape or not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected matching residual shape and finite positive epsilon")
        _check(residual, device, bf, m * h, 16)
    specs = []
    if op != 1:
        _check(scale, device, torch.float32, 1, 4)
        specs.extend([((m, h // 2), u8), (((m + 127) // 128 * 128, h // 16), u8)])
    if op != 2:
        specs.extend([((m, h), bf)] * (1 if op == 0 else 2))
    if out is None:
        out = tuple(torch.empty(shape, dtype=dtype, device=device) for shape, dtype in specs)
    else:
        inputs = (x, residual, weight, scale)
        for i, (t, (shape, dtype)) in enumerate(zip(out, specs, strict=True)):
            if t.shape != shape:
                raise ValueError(f"Expected output shape {shape}")
            _check(t, device, dtype, math.prod(shape), 16)
            for j, other in enumerate((*inputs, *out[:i])):
                if other is None:
                    continue
                a, b = t.data_ptr(), other.data_ptr()
                if a == b and ((op == 1 and i == j == 0) or (op != 2 and i == len(out) - 1 and j == 1)):
                    continue
                if a < b + other.nbytes and b < a + t.nbytes:
                    raise ValueError("Overlapping output buffers")
    q, s = (None, None) if op == 1 else out[:2]
    y = out[0] if op == 1 else None
    res = out[-1] if op != 2 else None
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream().cuda_stream
        args = (x, residual, weight, scale, q, s, y, res)
        rc = _library().run(op, m, eps, stream, *(t.data_ptr() if t is not None else None for t in args))
    if rc:
        raise RuntimeError(f"CUDA launch failed with error {rc}")
    return out


class FusedNormQuantNVFP4SM120:
    # The inverse input scale must be a finite positive FP32 device scalar.
    # Packed E2M1 and swizzled E4M3 bytes are followed by the BF16 residual sum.
    @staticmethod
    def gemma(x: Any, residual: Any, weight: Any, input_scale_inv: Any, eps: float = 1e-6,
              *, out: tuple[Any, ...] | None = None) -> tuple[Any, ...]:
        return _launch(0, x, residual, weight, input_scale_inv, eps, out)

    # Supports in-place output via out=(x, residual).
    @staticmethod
    def gemma_bf16(x: Any, residual: Any, weight: Any, eps: float = 1e-6,
                   *, out: tuple[Any, ...] | None = None) -> tuple[Any, ...]:
        return _launch(1, x, residual, weight, None, eps, out)

    @staticmethod
    def silu_awq(gate_up: Any, pre_quant_scale: Any, input_scale_inv: Any,
                 *, out: tuple[Any, ...] | None = None) -> tuple[Any, ...]:
        return _launch(2, gate_up, None, pre_quant_scale, input_scale_inv, 0.0, out)
