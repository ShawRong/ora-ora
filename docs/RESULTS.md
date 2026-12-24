# Ora-Ora benchmark summary

These results cover the [README benchmarks](../README.md) on RTX 5090 GPUs with CUDA 13.0.
The optimized pairs use both runtime and kernel optimizations.

## v0.2.0 NVFP4 preview (`--profile oh-my-gah`)

### DirectActor and live replay

The packaged [DirectActor runtime](../ora_ora/serving/direct_actor_runtime.py) runs a single action session.
`LazySuffix` flushes deferred tokens before the next turn or state export.
[TemporalRepeat](../ora_ora/serving/mtp_action_drafter.py) drafts from the previous action with zero additional weights.

| Steady state on RTX 5090 GPU 7 | Action P50 | Action P95 | Actor rate |
|---|---:|---:|---:|
| Lossless W8A16 | 79.16 ms | 82.75 ms | 12.63 Hz |
| W8A8 | 70.64 ms | 74.31 ms | 14.16 Hz |

The benchmark recorded bit-exact matches for 400/400 actions and 80/80 GDN snapshots (51.51 MB each).
These checks apply to the tested runs. W8A8 can change outputs.

In a separate live `1+1` replay on two RTX 5090s, DirectActor reached **76.15 ms P50 / 84.24 ms P95**.
P50 fell **30.8%** from the SGLang Actor's 109.99 ms. The maximum gap was 84.66 ms,
mid-episode think stall was 0.0 ms and 5/5 GDN snapshots matched.

The [single-GPU preview](../configs/single_gpu_actor_oh_my_gah_nvfp4.yaml) selects DirectActor.
For the [two-GPU preview](../configs/pair_2gpu_oh_my_gah_nvfp4.yaml), pass `--actor-runner direct_actor`
to override SGLang. Add `--no-fast-w8a8-prefill` for W8A16 prefill on either topology.

### Packaged SM120 kernels

`compute-sanitizer memcheck` reported zero errors. The timings below measure individual components.

| Kernel | Measurement | Verification |
|---|---|---|
| [Hybrid FP8 ViT](../ora_ora/kernels/vit_fp8_sm120.py) | 18.81 → 12.75 ms | 86/86 frames, minimum cosine similarity 0.999085 |
| [Fused SiLU+AWQ+NVFP4 and GemmaRMSNorm+NVFP4](../ora_ora/kernels/fused_norm_nvfp4_sm120.py) | −1.71 ms/turn | 117/117 bit-exact checks |
| [Zero-repack dual-pass FP8](../ora_ora/kernels/fp8_fp16acc_sm120.py) | 12.67 ms at `M=917`, 2.20×–4.62× at `M=16..128` | Maximum relative L2 error 0.0018 |
| [Single-GEMM three-term NVFP4](../ora_ora/kernels/fp8_fp16acc_sm120.py) | 11.57 ms at `M=917` | — |

### Real-time closed-loop simulation

Across six `abc-sim` tasks × five seeds, the NVFP4 preview completed **25/30 (83.3%)** episodes by 60 s,
**23/30 (76.7%)** by 45 s and **13/30 (43.3%)** by 30 s. Median time to success was **29.75 s**
among successful episodes. The Thinker produced **0/186 (0.00%)** empty plans.
Live GDN imports succeeded on **156/156 (100%)** attempts.

## Serving latency

The remaining tables report the original v0.1 measurements.

The servers processed recorded observations from `spell_bair` (seed 0) as fast as possible.
The pairs used asynchronous planning and W8A16 prefill.

| Deployment (Actor / Thinker) | Action P50 / P95 | Max gap | Total mid-episode planning stall | Effective rate |
|---|---:|---:|---:|---:|
| One GPU, unified FP8 (baseline) | 206.4 / 215.6 ms | 1,095.7 ms | 3,787.8 ms | 3.87 Hz |
| One GPU, unified FP8 (optimized) | 189.9 / 197.1 ms (`-18.5 ms` P95) | 1,016.2 ms | 3,592.2 ms | 4.19 Hz (`1.08×`) |
| Two GPUs, FP8 / FP8 | 129.9 / 131.4 ms | ~132 ms | 0.0 ms | 7.15 Hz |
| Two GPUs, NVFP4 / NVFP4 | 117.5 / 118.9 ms | ~120 ms | 0.0 ms | 7.86 Hz |
| Two GPUs, NVFP4 / FP8 | 116.9 / 118.4 ms | ~119 ms | 0.0 ms | 7.90 Hz |

The unified run had 75–77 actions and 19–20 planning calls. Each pair ran 80 actions and six planning calls.
The rates reflect both GPU count and planning frequency. The unified NVFP4 run stopped with a WebSocket error.

## Component latency

Actor measurements use one GPU with speculation off. Thinker measurements use DFlash2 for 32 tokens.

| Component | Baseline | Optimized |
|---|---:|---:|
| Actor P95, FP8 | 209.66 ms | 131.07 ms |
| Actor P95, NVFP4 | 141.24 ms | 119.45 ms |
| Thinker P50, FP8 | 198.9 ms | 181.7 ms |
| Thinker P50, NVFP4 | 153.2 ms | 125.6 ms |
| GDN transfer P50, all pairs | 234.1–234.8 ms | 1.66–1.71 ms |

The live transfers matched every 51.51 MB snapshot. The Actor stalled for about 0.24 ms per transfer.
A separate upstream TemporalRepeat test reduced NVFP4 Actor P50 from 137.68 ms to 102.21 ms
with W8A16 and the repeated-action guard off, or 90.59 ms with W8A8 and the guard on.
Ora-Ora v0.1.0 exposed the Actor drafter settings only.

The [SM120 dispatch table](../ora_ora/serving/dispatch_sm120.json) lists per-shape
measurements for the selected kernels. Some alternatives were slower in CUDA Graphs.
Relative to the default backend, NVFP4 MLP prefill at `M=1133` ran at 0.9649× with
`cute-dsl`, and GDN prefill ran at 0.4727× with FlashInfer 0.7.8. FP8 row GEMM
ran at 0.48× for large-N prefill and 0.89× for `M=5, N=64`. The `b12x` NVFP4
prefill result was inconclusive (0.8717× in isolation and 1.0174× in a graph).

## Closed-loop simulation

Each `abc-sim` run used the same six tasks and five seeds per task, with a 60-second limit.

| System | Success by 60 s | Success by 30 s | Median time to success | Empty plans |
|---|---:|---:|---:|---:|
| Baseline FP8, text only | 9/30 | 4/30 | 40.74 s | 26.85% |
| Baseline FP8, file transfer | 23/30 | 9/30 | 32.47 s | 0.54% |
| Ora-Ora FP8, shared memory | 23/30 | 14/30 | 29.57 s | 0.00% |
| Ora-Ora NVFP4, shared memory | 23/30 | 15/30 | 27.56 s | 0.51% |

Medians include successful episodes only. Empty-plan rates use executed Thinker calls.
GDN imports succeeded on 164/164 FP8 and 167/169 NVFP4 attempts with the shared-memory ring.

Full ablations and methodology will appear in the upcoming paper and technical blog.
