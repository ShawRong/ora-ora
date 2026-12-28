# Ora-Ora v0.5.0 Benchmark Summary

All measurements below were collected on NVIDIA RTX 5090 GPUs (`sm_120a`, CUDA 13.0) using frozen official
`policy-nvfp4` + `dflash2-nvfp4` (and `policy-fp8` + `dflash2-fp8`) weights.

**v0.5.0 Native Precision Contract:** `64` W4A4 MLPs + `88` strict `W8A16` Attn/GDN + strict BF16 ViT +
BF16 `lm_head` — **zero precision degradation** relative to official TensorRT-LLM NVFP4.

## 1. v0.5.0 2-GPU Full-Blood Accelerated Real-Time `abc-sim` (`2.0×` & `1.5×`, 36 Episodes)

Live 36-episode closed-loop `abc-sim` on 2× RTX 5090 (`1× Thinker + 1× DirectActor` + `VisionPeer` +
Prefix-Invariant Graph + Thinker SM120 v2 + `W4A4 M=16` DFlash2 Verify), `n=12` episodes per regime
(`6` tasks × `2` seeds), **`0` FOH faults**, **`0` CUDA errors**:

### `2.0×` Realtime (`60 Hz` Target / `66.7 ms` Budget)

| Engine / Mode (`policy-nvfp4 + dflash2-nvfp4`) | **SR / 12 (`canon/8`, `puzzle/4`)** | **TTS Mean / P50** | **`<=20s` Rate** | **Eff. Rate** | **Actor Server P50 / P95** | **Mid-Ep Stall** | **Chunk Underflows** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Official `TRT-LLM NVFP4`** (1-GPU unified) | `11/12 (91.7%)` | `22.41 / 20.88 s` | `5/12 (41.7%)` | `32.72 Hz` | `103.3 ms` P50 | `962–1,227 ms` | `98.7%` (`1,667/1,689`) |
| **`Ora-Ora v0.5.0` (`fixed_2.0`)** | **`12/12 (100.0%: 8/8, 4/4)`** | **`21.57 / 19.39 s`** | **`7/12 (58.3%)`** | **`42.49 Hz` (`1.30×`)** | **`49.64 / 55.04 ms` (`2.08×`)** | **`0.0 ms`** | **`17.4%` (`328/1,883`, `5.7×` fewer)** |
| **`Ora-Ora v0.5.0` (`thinkbrake_2.0`, opt-in)** | `10/12 (83.3%: 8/8, 2/4)` | **`17.39 s` P50** | — | `41.52 Hz` | `49.84 / 55.41 ms` | **`0.0 ms`** | — |

### `1.5×` Realtime (`45 Hz` Target / `111.1 ms` Budget)

| Engine / Mode (`policy-nvfp4 + dflash2-nvfp4`) | **SR / 12 (`canon/8`, `puzzle/4`)** | **Eff. Rate** | **Actor Server P50 / P95** | **Mid-Ep Stall** | **Chunk Underflows** |
|---|---:|---:|---:|---:|---:|
| **Official `TRT-LLM NVFP4`** (1-GPU unified) | `10/12 (83.3%)` | `31.0 Hz` | `~103 ms` P50 | `962–1,227 ms` | `98.4%` (`1,713/1,740`) |
| **`Ora-Ora v0.5.0` (`fixed_1.5`)** | **`12/12 (100.0%: 8/8, 4/4)`** | **`34.74 Hz`** | **`49.82 / 54.14 ms` (`2.07×`)** | **`0.0 ms`** | **`10.2%` (`176/1,732`, `9.7×` fewer)** |

- **Runtime Diagnostics (All 36 Live Episodes):** `5,045/5,461 (92.4%)` `VisionPeer` GPU-to-GPU ViT offloads, `1` fixed CUDA graph capture (`236` prefix-invariant reuses across replans), `0` generic fallbacks, `0` CUDA errors.
- **Scientific Honesty Note on SR:** The precision contract is 100% identical to official TRT-LLM NVFP4. Matched-or-higher closed-loop SR under accelerated real-time budgets comes from **`2.08×` faster Actor**, **`0.0 ms` mid-episode freezes**, **`5.7–9.7×` fewer underflows** (avoiding `wall_budget` timeouts and stop-start shocks), and the in-graph anti-stall repeat guard (`n=12` per regime carries ~±1 episode variance). `thinkbrake_2.0` uses opt-in [`AdaptiveSpeedController`](../ora_ora/coordinator/adaptive_speed.py) (entropy/contact-aware speed scaling with jerk metrics) to achieve the fastest P50 TTS (`17.39 s`).

## 2. Lossless Thinker SM120 v2 + Bit-Exact `W4A4 M=9..16` DFlash2 Kernel

Live RTX 5090 A/B evaluation of custom Thinker SM120 v2 (`thinker_sm120.py`) + bit-exact `W4A4 M=9..16` dual-MMA weight-reuse kernel (`w4a4_decode_sm120.cu`, also wired into DFlash2 drafter `PackedLinear` layers) + hardware-calibrated `W8A16` crossover (`1<=m<=8` decode, `9<=m<=16 & n<=256` split decode, `m>=512 & n>=8192` prefill):

| Benchmark (`policy-nvfp4 + dflash2-nvfp4`) | Baseline | **Ora-Ora v0.5.0 SM120 v2** | Delta / Verification |
|---|---:|---:|---|
| **`W4A4 M=9..16` DFlash2 verify kernel** | CUTLASS FP4 | **SM120 dual-MMA weight-reuse** | **`2.47×`** on DFlash2 verify shapes, **`max_abs = 0.0`** (bit-exact), `0/0/0/0` 4-mode `compute-sanitizer` |
| **Live 16-turn Thinker A/B (all turns)** | `811.65 ms` / `275.29 tok/s` | **`694.78 ms` / `319.98 tok/s`** | **`-14.4%` latency / `+16.2%` tok/s**, `0` errors |
| **Live 16-turn Thinker A/B (opening `t=0`)** | `2,373.5 ms` | **`1,941.2 ms` (`313.3 tok/s`)** | **`-432.3 ms (-18.2%)`**, P95 **`-851.8 ms (1.245×)`**, **`+17.4%` tok/s** |
| **Live 16-turn Thinker A/B (mid-turns)** | `298.4 tok/s` | **`335.4 tok/s`** | **`+12.4%` tok/s**, `0` errors |

## 3. Single-GPU Shared `1+1` + Attached `DFlashWorkerV2` (1× RTX 5090 Only)

[`SingleGpuDualRole`](../ora_ora/serving/single_gpu_dual_role.py) shares one `TpModelWorker` and KV pool across Actor + Thinker + native SGLang `DFlashWorkerV2` on **a single RTX 5090** (including headless MuJoCo EGL on the same GPU):

- **Zero Duplicate Target Weights (VRAM Peak):** **`14.20 GiB`** boot peak / **`16.11 GiB`** runtime peak / **`20.02 GiB`** combined peak with MuJoCo EGL (vs **`24.54 GiB`** official TRT-LLM policy-only).
- **Attached `DFlashWorkerV2` Speedup:** 1-GPU Thinker speed jumps **`~100 → 418.3 tok/s (4.18×)`** (`11.83 ms/step`, `4.95` accepted tokens/step), while Actor `_FixedAction` stays unchanged at **`60.7 ms`**.

### Live 24-Episode Single-GPU `abc-sim` Closed-Loop (`1× RTX 5090`)

| Regime (`SingleGpuDualRole`, `n=12`: 8 canon + 4 puzzles) | Baseline / Without DFlash2 | **v0.5.0 + Attached `DFlashWorkerV2`** | Improvement |
|---|---:|---:|---|
| **`1.0×` Realtime (`30 Hz`)** | TTS mean `30.59 s`, opening `1,680` (canon) / `3,100 ms` (puzzle), `436` slack slices | **`9/12 (75.0%: 8/8 canon, 1/4 puzzle)`**, TTS mean **`26.79 s` (`-3.80 s`)**, opening **`306–520 / 1,198–1,912 ms`**, **`173` slack slices** | `7/8` canon w/ `0` underflows (`30.1–30.3 Hz`), **`2.52×`** fewer slack slices |
| **`1.5×` Realtime (`45 Hz`)** | `7/12 (58.3%, 0/4 puzzle)`, `842` slack slices, `461.2 s` wall sum | **`9/12 (75.0%: 7/8 canon, 2/4 puzzles)`**, **`44.90 Hz`** canonical, **`16.83%`** underflows (vs TRT-LLM `98.45%`), **`278` slack slices**, **`378.8 s`** wall sum | **`+16.7 pts` SR** (`0/4 → 2/4` puzzles), **`3.03×`** fewer slack slices, **`-17.9%`** wall time |

## 4. `1.0×` Baseline vs Official `TensorRT-LLM NVFP4` (`v0.4.0` Preserved)

### 80-Turn `spell_bair_s0` Action Replay (Same RTX 5090 & Checkpoint)

Measured over 79 steady-state turns after warmup and graph capture (2×80 B2B `0 ms` slack and 80-turn `10 ms` paced):

| Engine (`policy-nvfp4`, `spell_bair_s0`) | Paced (`10 ms`) P50 / Mean (Hz) | B2B (`0 ms`) P50 / Mean (Hz) | Repeat / GDN Audit | Speedup vs Official TRT-LLM |
|---|---:|---:|---:|---:|
| **Official `TensorRT-LLM NVFP4`** (`1.3.0rc25`, `--precision mixed`) | `95.77 / 95.61 ms` (`10.44 Hz`) | `95.27 / 95.16 ms` (`10.50 Hz`) | WS+JPEG `98.40 / 98.29 ms` | `1.00×` |
| **`Ora-Ora v0.4.0` Strict `W8A16`** (flagship default, 9 SM120 kernels) | **`49.71 / 47.18 ms` (`20.11 Hz`)** | **`54.69 / 52.50 ms` (`18.29 Hz`)** | `repeat=True`, `80/80` GDN | **`1.74×–1.92×`** |
| **`Ora-Ora v0.4.0` Opt-In `W8A8`** (`--fast-w8a8-prefill`, 9 SM120 kernels) | **`44.82 / 41.98 ms` (`22.31 Hz`)** | **`49.08 / 46.63 ms` (`20.37 Hz`)** | `repeat=True`, `80/80` GDN | **`1.94×–2.14×`** |

- **9-Kernel Verification (`DirectActor`):** Both modes verified `399/399` warm persistent CUDA Graph replays (`100%` warm coverage), `80/80` valid finite `51,511,296`-byte pinned GDN snapshots, `20/20` standalone `resident_tokens=0` warm replays (`52.14 ms` W8A16 / `49.14 ms` W8A8), `9/9` (`54`-turn) mid-episode replan stress with `0` errors, and strict BF16 ViT verified (`vit_bf16_verified=True`).
- **Why Paced (`10 ms`) beats B2B (`0 ms`):** `DirectActor` uses `M=4` gated verification plus post-response `LazySuffix`, hiding `4.4–5.1 ms` of suffix KV/GDN commits behind real robot control slack while also avoiding back-to-back thermal/power throttling.

### Canonical 30-Episode `abc-sim` `suite1` Closed-Loop (`1.0×` `--sim-clock realtime`)

Six tasks × five matched seeds (`spell_abc`, `spell_cat`, `spell_bair`, `count_three_into_opaque_box`,
`reasoning_pnp_equation_completion`, `reasoning_pnp_maximize_number`), identical `abc-sim` preset:

| Engine / Mode | **SR / 30 (`<=30s / <=45s`)** | **Server P50 (Hz)** | **WS+JPEG P50** | **Mid-Ep Think Stall (Mean / Max)** | **Empty Plans** | **Live GDN Sync (Exp / Imp P50)** | **Errors** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Official `TRT-LLM NVFP4`** (1-GPU unified, `25.13 GiB` VRAM) | **`26/30 (86.7%)`** (`24 / 26`) | `97.49 ms` (`10.26 Hz`) | `100.53 ms` | `885.8 / 1,901.3 ms` | `0.00%` | N/A | `0` |
| **`Ora-Ora v0.4.0` Strict `W8A16`** (flagship default, 2-GPU `1+1`) | **`26/30 (86.7%)`** (`15 / 26`) | **`54.17 ms` (`18.46 Hz`)** | **`58.56 ms`** | **`0.0 / 0.0 ms`** | `0.55%` (`1/186`) | **`153/153 (100%)`** (`0.394 / 1.427 ms`) | **`0`** |
| **`Ora-Ora v0.4.0` Opt-In `W8A8`** (`--fast-w8a8-prefill`, 2-GPU `1+1`) | `21/30 (70.0%)` (`14 / 21`) | **`49.77 ms` (`20.09 Hz`)** | **`54.66 ms`** | **`0.0 / 0.0 ms`** | `0.00%` (`0/188`) | **`155/155 (100%)`** (`0.385 / 1.426 ms`) | **`0`** |

**Per-Task Closed-Loop Breakdown (`1.0×`):**

| Task (5 seeds each) | Official `TRT-LLM NVFP4` | `Ora-Ora v0.4.0` Strict `W8A16` | `Ora-Ora v0.4.0` Opt-In `W8A8` |
|---|---:|---:|---:|
| `spell_abc` | `5/5` | `4/5` | `4/5` |
| `spell_cat` | `5/5` | **`5/5`** | **`5/5`** |
| `spell_bair` | `5/5` | `4/5` | `4/5` |
| `count_three_into_opaque_box` | `5/5` | **`5/5`** | **`5/5`** |
| `reasoning_pnp_equation_completion` | `3/5` | **`3/5`** | `2/5` |
| `reasoning_pnp_maximize_number` | `3/5` | **`5/5`** | `1/5` |
| **Total** | **`26/30 (86.7%)`** | **`26/30 (86.7%)`** | `21/30 (70.0%)` |

*Both `Ora-Ora v0.4.0` `1.0×` closed-loop runs above used the 7-kernel `DirectActor` stack with `max_text_tokens=2048`,
in-graph anti-stall (`prevent_repeats=True`, `adaptive_action_temperature=True`, `base=0.05`), and `w_wait_ms=0.0`.
In a controlled 10-episode ablation (`spell_abc` + `spell_cat`), adding in-graph anti-stall raised `DirectActor`
from **`3/10 (30%)`** to **`10/10 (100%)`** at `54.37 ms` with zero latency overhead.
`W8A8` matches `W8A16` on canonical-camera tasks (`18/20`) at `49.77 ms` (`20.09 Hz`), but FP8 activation quantization
affects out-of-distribution `798`-token puzzle cameras (`8/10 → 3/10`), making strict `W8A16` the flagship default.*

**Hetero-Precision 9-Kernel Closed-Loop (`FP8 Thinker` + `9-Kernel NVFP4 DirectActor` over `pinned_shm`):**

| Pair (`9-Kernel NVFP4 DirectActor` + `FP8 Thinker`) | **SR / 30 (`<=30s / <=45s`)** | **Canonical 20 / Puzzles 10** | **Server P50 (Hz)** | **WS+JPEG P50** | **Mid-Ep Stall** | **Cross-Precision GDN Sync** |
|---|---:|---:|---:|---:|---:|---:|
| **`9-Kernel Strict W8A16` + `FP8 Thinker`** | `22/30 (73.3%)` (`12 / 22`) | `18/20` / `4/10` | **`52.02 ms` (`19.22 Hz`, `1.87×`)** | `56.48 ms` | **`0.0 ms`** | **`170/170 (100%)`** (`0.70 / 1.45 ms`) |
| **`9-Kernel Opt-In W8A8` + `FP8 Thinker`** | **`23/30 (76.7%)`** (`16 / 22`) | **`19/20`** / `4/10` | **`47.64 ms` (`20.99 Hz`, `2.05×`)** | `52.22 ms` | **`0.0 ms`** | **`160/160 (100%)`** (`0.43 / 1.45 ms`) |

*Both 9-kernel hetero-precision runs completed `30/30` episodes with `0` errors, `0` CUDA errors, all 9 SM120 kernels active (`-2.15 ms` W8A16 and `-2.13 ms` W8A8 closed-loop speedup vs 7-kernel), and `100%` finite cross-precision `51.51 MB` GDN transfers. Same-precision `NVFP4 Thinker + NVFP4 DirectActor` remains the unambiguous flagship (`26/30` at `1.0×`, `12/12` at `1.5×` & `2.0×`) over `FP8 Thinker` because `policy-fp8` quantizes all 88 Attn/GDN layers to `W8A8` while `policy-nvfp4` preserves strict `W8A16`.*

## 5. Transport, Vision, Single-GPU Shared & Multi-Robot Measurements

| Subsystem | Measurement | Verification |
|---|---|---|
| **Zero-copy SHM observations** ([`DirectShmClient`](../ora_ora/serving/direct_shm_transport.py)) | **`0.195 ms`** IPC (**`-12.3 ms`** E2E vs WS+JPEG) | Slot sequence, generation, server-scoped ring lifecycle (`v0.5.0`) |
| **Pipelined `PinnedShm` GDN ring** ([`gdn_transport_ring.py`](../ora_ora/serving/gdn_transport_ring.py)) | **`1.78 ms`** default / **`63.55 ms`** chunk-hashed (`0.394 ms` export + `1.427 ms` import in live `abc-sim`) | `153/153` (`100%`) W8A16 & `155/155` (`100%`) W8A8 finite `51.51 MB` snapshots |
| **Zero-GIL `2+1` camera-parallel `VisionPeer`** ([`vision_peer.py`](../ora_ora/serving/vision_peer.py)) | **`13.39 → 9.15 ms`** (`-4.25 ms` ViT), **`0.0 ms`** Thinker GIL; **`5,045/5,461 (92.4%)`** live offloads in 36-ep `v0.5.0` | Pinned SHM + `AF_UNIX`, strict BF16 parity |
| **1-GPU shared-weight `1+1` (`v0.5.0` + `DFlashWorkerV2`)** ([`SingleGpuDualRole`](../ora_ora/serving/single_gpu_dual_role.py)) | **`418.3 tok/s`** Thinker (`4.18×`), `11.83 ms/step`, `14.20 / 16.11 / 20.02 GiB` VRAM, **`1.5×` `9/12` (`2/4` puzzles)** | `0.042 ms` (`42 µs`) D2D copy, `0` errors across 24 live episodes |
| **1-GPU shared-weight `1+1` (`v0.4.0` baseline)** | **`10.58 Hz`** (`2.73×` vs monolithic FP8 `3.87 Hz`), **`137.8 ms`** max gap (`-87.4%`), **`13.87 GiB`** peak VRAM | `0.042 ms` (`42 µs`) D2D copy, `140/140` SHA-256 checks |
| **2-GPU `1+2` multi-robot fleet (`v0.4.0`)** ([`MultiActorHub`](../ora_ora/coordinator/multi_actor_hub.py)) | **`7.13 Hz`** aggregate across 2 robots, **`0.0 ms`** mid-episode stall/robot | `14/14` byte-exact snapshots (`721.16 MB`), zero cross-robot leakage |

## 6. Packaged SM120 Kernels (All 9 Kernels + `v0.5.0` `W4A4 M=9..16`)

Every packaged SM120 kernel passed 4-mode `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck` = `0/0/0/0`),
`100×` CUDA Graph buffer-swap replay, and dual-stream concurrency checks on RTX 5090 (`sm_120a`):

| # | Kernel | Role & Performance | Parity / Precision |
|---|---|---|---|
| 1 | [`w4a4_decode_sm120`](../ora_ora/kernels/w4a4_decode_sm120.py) | 64L NVFP4 MLP small-M decode (`M=1`: 96.5% GDDR7 peak, `32.7 µs`; `M=5`: 96.3% peak) + **`v0.5.0` `M=9..16` dual-MMA weight-reuse (`2.47×` on DFlash2 verify & drafter `PackedLinear`)** | Bit-exact (`max_abs=0.0`, `cos=1.0`), zero workspace |
| 2 | [`w4a4_prefill_sm120`](../ora_ora/kernels/w4a4_prefill_sm120.py) | 64L NVFP4 MLP tail-balanced CuTe-DSL prefill (`91.3%` TC, `-2.12 ms/t`) | Bit-exact (`max_abs=0.0`, `cos=1.0`) |
| 3 | [`w8a16_decode_sm120`](../ora_ora/kernels/w8a16_decode_sm120.py) | 88L FP8 single & fused dual-proj (`qkvz+ba`) decode (`90.4%` GDDR7 peak); **`v0.5.0` Thinker v2 split decode `M=9..16, N<=256`** | `rel_l2 <= 5.7e-5`, `cos=1.00000000` vs FP64 |
| 4 | [`w8a16_prefill_sm120`](../ora_ora/kernels/w8a16_prefill_sm120.py) | **Flagship default:** 88L strict lossless W8A16 prefill (wide + Split-K narrow-N + pre-scaled FP16); **`v0.5.0` Thinker v2 crossover `m>=512, n>=8192`** | Strict lossless W8A16 (`cos >= 0.999993`) |
| 5 | [`w8a8_prefill_fp16acc_sm120`](../ora_ora/kernels/w8a8_prefill_fp16acc_sm120.py) | **Opt-in (`--fast-w8a8-prefill`):** 88L W8A8 FP16-acc prefill w/ K-tile FP32 promo (`-3.63 ms/t`, `82.3%` TC) | `rel_l2 <= 0.0013`, `cos >= 0.999999` vs CUTLASS W8A8 |
| 6 | [`vit_w16a16_sm120`](../ora_ora/kernels/vit_w16a16_sm120.py) | Strict BF16/FP16 ViT: H16816 TMA GEMM + FA4 D=72 + QK-RoPE + split-K Add+LN (`vit_fp8=false`) | Strict BF16 ViT verified (`cos >= 0.99999`) |
| 7 | [`gdn_sm120`](../ora_ora/kernels/gdn_sm120.py) | 24L Gated DeltaNet fused chunk-HO / KKT-WU prefill & single-token decode | Strict lossless parity vs reference GDN |
| 8 | [`wave3_epilogue_norm_sm120`](../ora_ora/kernels/wave3_epilogue_norm_sm120.py) | Fused `SiLU*Mul+NVFP4` & `Add+RMSNorm+Quant` (`-1.42 ms/t`, **480 launches cut/turn**) | Bit-exact `SiLU*Mul+NVFP4` & residual (`0` pad-SF bytes) |
| 9 | [`attn_sm120`](../ora_ora/kernels/attn_sm120.py) | 8L Full-Attention fusion: `QK-Norm+MRoPE+KV-Append` + split-KV decode/prefill (`-1.02 to -1.21 ms/t`, **182 launches cut/turn**) | Strict lossless (`min_cos >= 0.999991` vs FI / `0.999997` vs FP32) |

*(Additional opt-in/legacy kernels retained: [`fused_norm_nvfp4_sm120.py`](../ora_ora/kernels/fused_norm_nvfp4_sm120.py) `-1.71 ms/t` `117/117` bit-exact, [`fp8_fp16acc_sm120.py`](../ora_ora/kernels/fp8_fp16acc_sm120.py), and opt-in [`vit_fp8_sm120.py`](../ora_ora/kernels/vit_fp8_sm120.py) off by default.)*

## 7. Historical SGLang Baselines & 150-Episode GDN Ablation

### SGLang Replay Baselines (`spell_bair_s0`)

| Deployment (Actor / Thinker) | Action P50 / P95 | Max gap | Mid-episode stall | Effective rate |
|---|---:|---:|---:|---:|
| 1-GPU unified FP8 baseline | `206.4 / 215.6 ms` | `1,095.7 ms` | `3,787.8 ms` | `3.87 Hz` |
| 1-GPU unified FP8 optimized | `189.9 / 197.1 ms` | `1,016.2 ms` | `3,592.2 ms` | `4.19 Hz` |
| 2-GPU SGLang `1+1` (FP8 / FP8) | `129.9 / 131.4 ms` | `~132 ms` | `0.0 ms` | `7.15 Hz` |
| 2-GPU SGLang `1+1` (NVFP4 / NVFP4) | `117.5 / 118.9 ms` | `~120 ms` | `0.0 ms` | `7.86 Hz` |
| 2-GPU SGLang `1+1` (NVFP4 / FP8) | `116.9 / 118.4 ms` | `~119 ms` | `0.0 ms` | `7.90 Hz` |

### Closed-Loop `abc-sim` GDN Causal Ablation (`1.0×`, 30 Episodes Each)

| System | Success by 60 s | Success by 30 s | Median TTS | Empty plans | Live GDN imports |
|---|---:|---:|---:|---:|---:|
| FP8 SGLang, text only | `9/30` (`30.0%`) | `4/30` | `40.74 s` | `26.85%` | — |
| FP8 SGLang, file transfer | `23/30` (`76.7%`) | `9/30` | `32.47 s` | `0.54%` | — |
| FP8 SGLang, `pinned_shm` | `23/30` (`76.7%`) | `14/30` | `29.57 s` | `0.00%` | `164/164` |
| NVFP4 SGLang, `ordinary` | `23/30` (`76.7%`) | `15/30` | `27.56 s` | `0.51%` | `167/169` (`98.8%`) |
| NVFP4 SGLang, `oh-my-gah` | `25/30` (`83.3%`) | `13/30` | `29.75 s` | `0.00%` | `156/156` (`100%`) |
| **NVFP4 `DirectActor` Strict `W8A16` (v0.4.0 default)** | **`26/30` (`86.7%`)** | **`15/30`** | **`26.57 s`** | **`0.55%`** | **`153/153` (`100%`)** |
