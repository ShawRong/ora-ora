# Ora-Ora benchmark summary

These results cover the [README benchmarks](../README.md) on RTX 5090 GPUs with CUDA 13.0.
The optimized pairs use both runtime and kernel optimizations.

## NVFP4 serving and replay verification

The measurements cover three workloads. DirectActor reports a single Actor's rate,
the shared worker includes planning, and the fleet rate combines both robots.

### DirectActor

[DirectActor](../ora_ora/serving/direct_actor_runtime.py) serves one action session.
`TemporalRepeat` proposes tokens from the previous action without separate drafter weights.
The target verifies the block. If it rejects a token, DirectActor restores the GDN state
at the end of the accepted prefix. `LazySuffix` flushes deferred tokens before the next
turn or state export.

| Standalone Actor prefill | Action P50 | Action P95 | Action Mean | `M=5` Full P50 | Actor rate |
|---|---:|---:|---:|---:|---:|
| Strict W8A8 (`--profile oh-my-gah`) | **56.77 ms** | **58.88 ms** | **54.31 ms** | **48.74 ms** (`n=50`) | **17.61 Hz** |
| Lossless W8A16 (`--no-fast-w8a8-prefill`) | **70.63 ms** | **72.97 ms** | **68.47 ms** | **61.69 ms** (`n=44`) | **14.16 Hz** |

The persistent action graph reduced stream synchronizations from **9.5 to 1 per turn**, keeps the
vision encoder in **strict BF16** (`vit_fp8: false`, verified at startup and graph capture), and wires
all four v0.3.1 strict-precision SM120 kernels (`w4a4_decode_sm120`, `w4a4_prefill_sm120`,
`w8a16_decode_sm120` single + fused `dual_qkvz_ba`, and `w8a8_prefill_fp16acc_sm120` when W8A8 prefill
is active) alongside fused normalization/NVFP4 quantization. Standalone action sessions without an
opening prefill (`resident_tokens=0`) also enter the persistent action graph from turn 1 (`20/20` warm
turns replayed on graph, `56.50 ms` warm P50), and `debug_fields=True` preserves persistent-graph replay
via lightweight runtime diagnostics counters.

| Replay verification (v0.3.1 packaged DirectActor, 2×80 turns) | W8A8 (`oh-my-gah`) | Lossless W8A16 |
|---|---:|---:|
| Cross-cycle self-determinism (`repeat`) | **100% (`True`)** | **100% (`True`)** |
| Valid pinned GDN snapshots (`51,511,296` bytes, 24 layers) | **80/80** | **80/80** |
| Strict BF16 ViT verified (`ORA_VIT_FP8=0`) | **Yes** | **Yes** |
| Warm persistent CUDA Graph coverage (`generic_prefill_fallbacks`) | **100% (`0`)** | **100% (`0`)** |
| `w4a4_decode_sm120` + `w4a4_prefill_sm120` + `w8a16_decode_sm120` active | **Yes** | **Yes** |
| `w8a8_prefill_fp16acc_sm120` active | **Yes** | Off (W8A16) |

W8A8 and W8A16 can produce different outputs. Both the [single-GPU preview](../configs/single_gpu_actor_oh_my_gah_nvfp4.yaml)
and the [two-GPU preview](../configs/pair_2gpu_oh_my_gah_nvfp4.yaml) default to DirectActor under `--profile oh-my-gah`.

### Shared-weight `1+1` on one 32 GB RTX 5090

The two-process deployment ran out of memory. The [shared worker](../ora_ora/serving/single_gpu_dual_role.py)
kept one copy of the NVFP4 weights and separate KV and GDN slots for the two roles.
Peak VRAM was **13.87 GiB** with the [single-GPU configuration](../configs/single_gpu_shared_1plus1_nvfp4.yaml).
The in-VRAM device-to-device copy of 51.51 MB took **0.042 ms (42 µs)**.
The run recorded 100% SHA-256 agreement and zero cross-contamination in **140/140** checks.
The copy timing excludes verification.

| One-GPU measurement | Monolithic FP8 baseline | Shared NVFP4 `1+1` | Change |
|---|---:|---:|---:|
| Effective action rate | 3.87 Hz | **10.58 Hz** | 2.73× |
| Maximum inter-action gap | 1,095.7 ms | **137.80 ms** | −87.4% |

The shared worker recorded **77.8 ms P50 / 110.6 ms P95** action latency.
The comparison includes differences in precision and scheduling.

### Multi-robot `1+N`

In the live [`1+2` configuration](../configs/fleet_1plus2_nvfp4.yaml),
[MultiActorHub](../ora_ora/coordinator/multi_actor_hub.py) serialized requests to one
Thinker on GPU 6. Each robot had its own Actor session, transfer sequence and phase gate.

| Robot | Task | Mid-episode think stall |
|---|---|---:|
| `robot_0` | `spell_bair` | 0.0 ms |
| `robot_1` | `spell_cat` | 0.0 ms |

All **14/14 snapshots (721.16 MB)** matched byte for byte with zero cross-robot
contamination. Two Actors time-sharing one Actor GPU produced **7.13 Hz aggregate**.
The stall measurement covers time spent waiting for mid-episode plans. The hub
waits synchronously for opening plans.

## SGLang serving baselines

For the unified and disaggregated baselines, servers processed recorded observations
from `spell_bair` (seed 0) as fast as possible.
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

## Component latency and ablations

The single-GPU SGLang Actor ablation disabled speculation to isolate kernel latency.
The Thinker used DFlash2 for 32 tokens. The GDN row measures live transfers between two GPUs.

| Component | Baseline | Optimized |
|---|---:|---:|
| Actor P95, FP8 | 209.66 ms | 131.07 ms |
| Actor P95, NVFP4 | 141.24 ms | 119.45 ms |
| Thinker P50, FP8 | 198.9 ms | 181.7 ms |
| Thinker P50, NVFP4 | 153.2 ms | 125.6 ms |
| GDN transfer P50, all pairs | 234.1–234.8 ms | 1.66–1.71 ms |

The live transfers matched every 51.51 MB snapshot. The Actor stalled for about 0.24 ms per transfer.
The pinned ring was 137×–141× faster than file transfer in these two-GPU runs.
The shared worker's 0.042 ms copy stays on one GPU.

## Packaged SM120 kernels

All kernels below passed 4-mode `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`) with zero errors and 100× CUDA Graph buffer-swap replay checks.

| Kernel | Measurement | Verification |
|---|---|---|
| [Strict W4A4 NVFP4 small-M decode](../ora_ora/kernels/w4a4_decode_sm120.py) | `M=1`: 96.5% GDDR7 peak (`32.74 µs` gate\_up); `M=5`: 96.3% peak (`32.82 µs` gate\_up, `18.60 µs` down) | Bit-exact (`max_abs=0.0`, `rel_l2=0.0`, `cos=1.0`), zero workspace/atomics |
| [Strict W4A4 NVFP4 prefill](../ora_ora/kernels/w4a4_prefill_sm120.py) | Two-phase tail-balanced CuTe-DSL (`256×128×128`), 91.32% TC active (`-2.12 ms/turn` isolated vs FlashInfer CUTLASS) | Bit-exact (`max_abs=0.0`, `rel_l2=0.0`, `cos=1.0`), 128/128 graph-captured hits |
| [Strict W8A16 FP8 single & dual-proj decode](../ora_ora/kernels/w8a16_decode_sm120.py) | Up to 90.4% GDDR7 peak; fused `in_proj_qkvz + in_proj_ba` dual projection | `rel_l2 <= 5.7e-5`, `cos=1.00000000` vs FP64 reference |
| [Strict W8A8 FP8-FP16-acc prefill](../ora_ora/kernels/w8a8_prefill_fp16acc_sm120.py) | **−3.63 ms/turn** across 88 Ora prefill layers (`12.33 → 8.70 ms`, 82.25% TC active) | `rel_l2 <= 0.0013`, `cos >= 0.999999` vs CUTLASS W8A8 FP32-acc |
| [Hybrid FP8 ViT (opt-in, off by default)](../ora_ora/kernels/vit_fp8_sm120.py) | 18.81 → 12.75 ms (1.48×); disabled by default (`vit_fp8: false`) in v0.3.1 | 86/86 frames, minimum cosine similarity 0.999085 |
| [Fused SiLU+AWQ+NVFP4 and GemmaRMSNorm+NVFP4](../ora_ora/kernels/fused_norm_nvfp4_sm120.py) | −1.71 ms/turn | 117/117 bit-exact checks |
| [Zero-repack dual-pass FP8](../ora_ora/kernels/fp8_fp16acc_sm120.py) | 12.67 ms at `M=917`, 2.20×–4.62× at `M=16..128` | Maximum relative L2 error 0.0018 |
| [Single-GEMM three-term NVFP4](../ora_ora/kernels/fp8_fp16acc_sm120.py) | 11.57 ms at `M=917` | — |

The [SM120 dispatch table](../ora_ora/serving/dispatch_sm120.json) lists per-shape
measurements for the selected kernels. Some alternatives were slower in CUDA Graphs.
Relative to the default backend, NVFP4 MLP prefill at `M=1133` ran at 0.9649× with
`cute-dsl`, and GDN prefill ran at 0.4727× with FlashInfer 0.7.8. FP8 row GEMM
ran at 0.48× for large-N prefill and 0.89× for `M=5, N=64`. The `b12x` NVFP4
prefill result was inconclusive (0.8717× in isolation and 1.0174× in a graph).

## Closed-loop simulation

Each `abc-sim` run used the same six tasks and five seeds per task, with a 60-second limit.

| System | Success by 60 s | Success by 30 s | Median time to success | Empty plans | Live GDN imports |
|---|---:|---:|---:|---:|---:|
| Baseline FP8, text only | 9/30 | 4/30 | 40.74 s | 26.85% | — |
| Baseline FP8, file transfer | 23/30 | 9/30 | 32.47 s | 0.54% | — |
| Ora-Ora FP8, shared memory | 23/30 | 14/30 | 29.57 s | 0.00% | 164/164 |
| Ora-Ora NVFP4, ordinary | 23/30 | 15/30 | 27.56 s | 0.51% | 167/169 (98.8%) |
| Ora-Ora NVFP4, preview | 25/30 | 13/30 | 29.75 s | 0.00% | 156/156 (100%) |

Medians include successful episodes only. Empty-plan rates use executed Thinker calls.
Both NVFP4 runs used shared memory. The preview completed **23/30 (76.7%)** episodes
by 45 s, produced **0/186** empty plans and imported **156/156** GDN snapshots.
The file-backed FP8 run measured 302.1 ms per live transfer.

Full ablations and methodology will appear in the upcoming paper and technical blog.
