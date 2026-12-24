# Ora-Ora benchmark summary

These results cover the [README benchmarks](../README.md) on RTX 5090 GPUs with CUDA 13.0.
The optimized pairs use both runtime and kernel optimizations.

## Serving latency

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
Ora-Ora v0.1.0 exposes the Actor drafter settings only.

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
