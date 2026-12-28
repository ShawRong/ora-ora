<div align="center">

<img src="docs/assets/hero_banner.png" alt="Ora-Ora: Disaggregated Thinker–Actor Serving for Reasoning-Action Models" width="100%"/>

<br/>

<p>
  <a href="pyproject.toml"><img src="docs/assets/badges/version.svg" alt="Release: v0.5.0" height="24"/></a>
  <a href="LICENSE"><img src="docs/assets/badges/license.svg" alt="License: Apache-2.0" height="24"/></a>
  <a href="pyproject.toml"><img src="docs/assets/badges/python.svg" alt="Python 3.12+" height="24"/></a>
  <a href="#merry-christmas"><img src="docs/assets/badges/holiday.svg" alt="Merry Christmas: Dec 25, 2026" height="24"/></a>
</p>

</div>

# Ora-Ora

**Ora-Ora** serves Amazon FAR’s `Ora-FP8` and `Ora-NVFP4` reasoning-and-action models on NVIDIA RTX 5090 (`sm_120a`).
The Actor keeps streaming robot actions while the Thinker replans asynchronously, exchanging a fixed **51.51 MB**
Gated DeltaNet (GDN) recurrent-state snapshot over pinned shared memory in `O(1)` time regardless of context length.

**v0.5.0 Headline (100% Native `policy-nvfp4 + dflash2-nvfp4` Precision — 64 W4A4 MLPs + 88 Strict W8A16 Attn/GDN + BF16 ViT + BF16 `lm_head`, Zero Precision Degradation):**
- **2-GPU Full-Blood (`1× Thinker + 1× DirectActor` + `VisionPeer` + Prefix-Invariant Graph + Thinker SM120 v2 + `W4A4 M=16` DFlash2 Verify):**
  On live 36-episode closed-loop `abc-sim` across accelerated real-time clocks (`n=12` per regime, `0` FOH faults, `0` CUDA errors), **Ora-Ora v0.5.0 (`fixed_2.0` / `fixed_1.5`)** achieves **`12/12 (100.0%: 8/8 canon + 4/4 puzzles)`** at both **`2.0×` (`42.49 Hz`, Actor P50 `49.64 ms`, `17.4%` underflows vs TRT-LLM `98.7%`)** and **`1.5×` (`34.74 Hz`, Actor P50 `49.82 ms`, `10.2%` underflows vs TRT-LLM `98.4%`)**, with **`0.0 ms`** mid-episode stall (vs **`962–1,227 ms`**) vs Official `TensorRT-LLM NVFP4` (`11/12 = 91.7%` at `2.0×`, `10/12 = 83.3%` at `1.5×`).
- **Lossless Thinker SM120 v2 + Bit-Exact `W4A4 M=9..16` DFlash2 Kernel:** Custom SM120 `W4A4 M=9..16` dual-MMA weight-reuse kernel runs **`2.47×`** faster on DFlash2 verify shapes (**`max_abs = 0.0`** bit-exact, `0/0/0/0` `compute-sanitizer`), pushing live 16-turn Thinker throughput from **`275.29 → 319.98 tok/s (+16.2%)`** and opening turn `t=0` latency **`2,373.5 → 1,941.2 ms (-18.2%)`**.
- **Single-GPU Shared `1+1` + Attached `DFlashWorkerV2` (`SingleGpuDualRole`):** Shares one `TpModelWorker` & KV pool across Actor + Thinker + DFlash2 drafter on **1× RTX 5090** (**`14.20 GiB`** boot / **`16.11 GiB`** runtime / **`20.02 GiB`** combined with MuJoCo EGL vs `24.54 GiB` official TRT-LLM policy-only), jumping Thinker speed **`~100 → 418.3 tok/s (4.18×)`** and lifting `1.5×` closed-loop SR from **`7/12 (58.3%, 0/4 puzzles) → 9/12 (75.0%, 2/4 puzzles)`**.
- **1.0× Baseline Preserved (`v0.4.0`):** Matches Official `TensorRT-LLM NVFP4` **`26/30 (86.7%)`** at **`1.80×`** closed-loop speed (**`54.17 ms` vs `97.49 ms`** Server P50, **`49.71 ms`** Paced `20.11 Hz`) with **`0.0 ms`** mid-episode stall.

> A paper and technical blog post covering the state-transfer experiments, serving architecture, and SM120 kernels are in preparation.

![Ora-Ora v0.5.0 vs official TensorRT-LLM NVFP4 on RTX 5090](docs/assets/ora_ora_slogan.svg)

## What’s New in v0.5.0

- **2-GPU Full-Blood Runtime Stack:**
  - **Prefix-Invariant `DirectActor` Graph Reuse + Bounded Idle Recovery:** Reuses a single fixed CUDA graph across replans (`1` capture, `236` prefix-invariant reuses across 36 episodes, `0` CUDA errors) and pairs with `BoundedWaitCoordinator` idle/guard-fire triggers (`max_idle_chunks`, `guard_fire_replan_thresh`).
  - **Opt-In `VisionPeer` GPU-to-GPU ViT Offload + GIL Yield Fix:** Achieves **`5,045/5,461 (92.4%)`** ViT offloads over pinned SHM + `AF_UNIX`, with SGLang idle scheduler GIL yield preventing `VisionPeer` starvation.
  - **`DirectShm` Server-Scoped Ring Lifecycle:** Preserves the zero-copy observation ring across multi-episode `DirectBackend.close()`.
  - **Opt-In Entropy & Contact-Aware Adaptive Speed (`AdaptiveSpeedController`):** Dynamically scales action execution speed with jerk metrics (`ora_ora/coordinator/adaptive_speed.py`), reaching **`17.39 s`** P50 TTS on `thinkbrake_2.0`.
- **Lossless Thinker SM120 v2 + `W4A4 M=9..16` DFlash2 Kernel:** Bit-exact dual-MMA weight-reuse kernel for `M=9..16` DFlash2 verification and drafter `PackedLinear` layers, paired with hardware-calibrated Thinker `W8A16` crossover (`1<=m<=8` decode, `9<=m<=16 & n<=256` split decode, `m>=512 & n>=8192` prefill).
- **Single-GPU Shared `1+1` + Attached `DFlashWorkerV2`:** Strict `W8A16` deadline-aware slack interleaving with native SGLang `DFlashWorkerV2` attached directly onto the shared worker (`11.83 ms/step`, `4.95` accepted tokens/step, `418.3 tok/s`).

## Key Contributions

- **Disaggregated Thinker–Actor with `O(1)` GDN State Transfer.** The Actor owns the live 24-layer GDN state (**51.51 MB**, independent of context length) and exports it over a pipelined pinned shared-memory ring (`1.78 ms` default / `63.55 ms` chunk-hashed; `0.39 ms` export + `1.43 ms` import in live `abc-sim`, no NVLink or P2P required). **NVFP4 (`policy-nvfp4`) is the flagship checkpoint** (strict `W8A16` on all 88 Attn/GDN layers + `group-16` AWQ `NVFP4` MLPs); legacy FP8 configs remain supported for compatibility.
- **9+ Packaged SM120 (`sm_120a`) Kernels — Strict `W8A16` Flagship Default.** Covers the full Ora forward pass and DFlash2 verification: bit-exact `w4a4_decode_sm120` (now including `M=9..16` dual-MMA weight-reuse) & CuTe-DSL `w4a4_prefill_sm120`, `w8a16_decode_sm120` (single + dual-projection), strict lossless `w8a16_prefill_sm120` (and opt-in `w8a8_prefill_fp16acc_sm120`), strict-BF16 `vit_w16a16_sm120`, 24-layer `gdn_sm120`, fused inter-layer `wave3_epilogue_norm_sm120`, and strict-lossless 8-layer `attn_sm120`.
- **Persistent Prefix-Invariant Action Graph (`M=4` + `LazySuffix` + In-Graph Anti-Stall).** `DirectActor` executes a single-sync persistent CUDA Graph with zero-weight `TemporalRepeat` verification (`M=4` and opt-in `target_rooted_verify`), hides `4.4–5.1 ms` of suffix KV/GDN commits behind control slack, reuses the captured graph across plan injections (`prefix_invariant_graph`), and runs zero-overhead in-graph `prevent_repeats` + `adaptive_action_temperature` (`base=0.05`).
- **Zero-Copy Observation, Multi-GPU Vision & Single-GPU Shared Extensions.** `DirectShmClient` cuts host-to-Actor observation transport to **`0.195 ms`** (`-12.3 ms` E2E vs WS+JPEG); `VisionPeer` offloads ViT work across GPUs (`92.4%` hit rate); and `SingleGpuDualRole` brings disaggregated `1+1` + `DFlashWorkerV2` to a single 32 GB RTX 5090.

## Quickstart

From the repository root with Python 3.12 or newer, inspect launch plans on CPU:

```bash
python3 -m pip install -e ".[serve]"
ora-ora doctor
ora-ora serve --profile ordinary --config configs/pair_2gpu_nvfp4.yaml --dry-run
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml --dry-run
```

| Serving profile | Actor runner & prefill default | Opt-in W8A8 | Action-only drafting |
|---|---|---|---|
| `ordinary` (default) | SGLang Actor, lossless `W8A16` (official FP8/NVFP4) | `--fast-w8a8-prefill` | Zero-weight `TemporalRepeat` |
| `oh-my-gah` (flagship SM120) | `DirectActor` (pairs/single-GPU), **strict lossless `W8A16`** | `--fast-w8a8-prefill` or `mixed_prefill_w8a8: true` | Zero-weight `TemporalRepeat` (`M=4`) |

For live GPU serving, follow [docs/INSTALLATION.md](docs/INSTALLATION.md) to set up upstream Ora, export `ORA_REPO_DIR`, and download checkpoints.

```bash
ora-ora install-overlay --ora-root "$ORA_REPO_DIR"
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --check
ora-ora doctor --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml

# Flagship 2-GPU 1+1 (DirectActor strict W8A16 + NVFP4 Thinker):
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml

# Full-blood v0.5 Thinker SM120 v2 + VisionPeer + Prefix-Invariant Graph:
ORA_THINKER_SM120_KERNELS=1 ORA_PREFIX_INVARIANT_GRAPH=1 \
  ORA_VISION_PEER_SOCKET=/dev/shm/ora-vision.sock \
  ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml
```

### Shared-weight single GPU & `1+N` robot fleets

```bash
ora-ora serve --profile oh-my-gah --config configs/single_gpu_shared_1plus1_nvfp4.yaml --dry-run
ora-ora serve --profile ordinary --config configs/fleet_1plus2_nvfp4.yaml --dry-run
```

- **One 32 GB GPU (`SingleGpuDualRole`):** Shares one copy of native `policy-nvfp4` weights with separate KV/GDN slots (**14.20 GiB** boot / **16.11 GiB** runtime / **20.02 GiB** combined with MuJoCo EGL, **42 µs** D2D GDN copy) and optional attached `DFlashWorkerV2` (**418.3 tok/s** Thinker). Configure via [configs/single_gpu_shared_1plus1_nvfp4.yaml](configs/single_gpu_shared_1plus1_nvfp4.yaml) and `DualRoleConfig.from_yaml(path)`.
- **One Thinker, `N` robots (`MultiActorHub`):** Private Actor sessions and serialized Thinker over `pinned_shm` (**7.13 Hz** aggregate across 2 robots in `1+2` SGLang mode, **0.0 ms** mid-episode stall, **14/14** byte-exact snapshots).

## Thinker–Actor Architecture

![One Actor and one Thinker share a fixed-size GDN snapshot](docs/assets/architecture_1plus1.svg)

In a two-GPU pair, Actor and Thinker expose independent WebSocket endpoints coordinated by
[`BoundedWaitCoordinator`](ora_ora/coordinator/bounded_wait.py) and [`StalenessPhaseGate`](ora_ora/coordinator/phase_gate.py).
Opening plans run synchronously (`sync_opening_think: true`), while mid-episode replans run asynchronously (`w_wait_ms: 0.0`)
using the live 51.51 MB `pinned_shm` GDN ring. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design.

## RTX 5090 Benchmarks

All measurements below were collected on NVIDIA RTX 5090 GPUs (`sm_120a`, CUDA 13.0) using official frozen
`policy-nvfp4` + `dflash2-nvfp4` (and `policy-fp8` + `dflash2-fp8`) weights. See [docs/RESULTS.md](docs/RESULTS.md)
for full breakdowns, Thinker SM120 v2 A/B results, kernel verification receipts, and historical `v0.4.0` / SGLang baselines.

### 1. v0.5.0 2-GPU Full-Blood Accelerated Real-Time `abc-sim` (`2.0×` & `1.5×`, 36 Episodes)

2× RTX 5090 (`1× Thinker + 1× DirectActor` + `VisionPeer` + Prefix-Invariant Graph + Thinker SM120 v2 + `W4A4 M=16` DFlash2 Verify), `n=12` episodes per regime (`6` tasks × `2` seeds), `0` FOH faults, `0` CUDA errors:

| Regime & Engine (`policy-nvfp4 + dflash2-nvfp4`) | **SR / 12 (`canon/8`, `puzzle/4`)** | **TTS Mean / P50 (`<=20s`)** | **Eff. Rate** | **Actor Server P50 / P95** | **Mid-Ep Stall** | **Chunk Underflows** |
|---|---:|---:|---:|---:|---:|---:|
| **`2.0×` Official `TRT-LLM NVFP4`** (`60 Hz` target / `66.7 ms`) | `11/12 (91.7%)` | `22.41 / 20.88 s` (`5/12 = 41.7%`) | `32.72 Hz` | `103.3 ms` P50 | `962–1,227 ms` | `98.7%` (`1,667/1,689`) |
| **`2.0×` `Ora-Ora v0.5.0` (`fixed_2.0`)** | **`12/12 (100.0%: 8/8, 4/4)`** | **`21.57 / 19.39 s` (`7/12 = 58.3%`)** | **`42.49 Hz` (`1.30×`)** | **`49.64 / 55.04 ms` (`2.08×`)** | **`0.0 ms`** | **`17.4%` (`328/1,883`, `5.7×` fewer)** |
| **`2.0×` `Ora-Ora v0.5.0` (`thinkbrake_2.0`, opt-in)** | `10/12 (83.3%: 8/8, 2/4)` | **`17.39 s` P50** | `41.52 Hz` | `49.84 / 55.41 ms` | **`0.0 ms`** | — |
| **`1.5×` Official `TRT-LLM NVFP4`** (`45 Hz` target / `111.1 ms`) | `10/12 (83.3%)` | — | `31.0 Hz` | `~103 ms` P50 | `962–1,227 ms` | `98.4%` (`1,713/1,740`) |
| **`1.5×` `Ora-Ora v0.5.0` (`fixed_1.5`)** | **`12/12 (100.0%: 8/8, 4/4)`** | — | **`34.74 Hz`** | **`49.82 / 54.14 ms` (`2.07×`)** | **`0.0 ms`** | **`10.2%` (`176/1,732`, `9.7×` fewer)** |

- **Runtime diagnostics (all 36 episodes):** `5,045/5,461 (92.4%)` `VisionPeer` ViT offloads, `1` fixed CUDA graph capture (`236` prefix-invariant reuses across replans), `0` generic fallbacks, `0` CUDA errors.
- **Precision & SR note:** Ora-Ora v0.5.0 enforces the exact same native NVFP4 precision contract as official TRT-LLM (`64` W4A4 MLPs + `88` strict W8A16 Attn/GDN + BF16 ViT + BF16 `lm_head`). Higher closed-loop SR under accelerated `1.5×`/`2.0×` budgets comes from `2.08×` faster Actor, `0.0 ms` mid-episode freezes, `5.7–9.7×` fewer underflows (avoiding `wall_budget` timeouts and stop-start shocks), and the in-graph anti-stall repeat guard (`n=12` per regime carries ~±1 episode variance).

### 2. Lossless Thinker SM120 v2 + `W4A4 M=9..16` DFlash2 (Live RTX 5090 A/B)

| Benchmark (Same Native `policy-nvfp4 + dflash2-nvfp4`) | Baseline | **Ora-Ora v0.5.0 SM120 v2** | Improvement & Verification |
|---|---:|---:|---|
| **DFlash2 verify `W4A4 M=9..16` kernel** | CUTLASS FP4 | **SM120 dual-MMA weight-reuse** | **`2.47×`** on verify shapes, **`max_abs = 0.0`** (bit-exact), `0/0/0/0` `compute-sanitizer` |
| **16-turn Thinker A/B (all turns)** | `811.65 ms` / `275.29 tok/s` | **`694.78 ms` / `319.98 tok/s`** | **`-14.4%` latency / `+16.2%` tok/s**, `0` errors |
| **16-turn Thinker A/B (opening `t=0` / mid-turns)** | `2,373.5 ms` (`t=0`) | **`1,941.2 ms` (`313.3 tok/s`)** / **`335.4 tok/s`** | **`-432.3 ms (-18.2%)`**, P95 **`-851.8 ms (1.245×)`**, mid **`+12.4%`** |

### 3. Single-GPU Shared `1+1` + Attached `DFlashWorkerV2` (1× RTX 5090 Only, incl. MuJoCo EGL)

| Metric / Regime (`SingleGpuDualRole` on 1× RTX 5090) | Baseline / No DFlash2 | **v0.5.0 + Attached `DFlashWorkerV2`** | Key Gains |
|---|---:|---:|---|
| **VRAM Peak (Single `TpModelWorker` + KV Pool)** | `24.54 GiB` (TRT-LLM policy-only) | **`14.20` boot / `16.11` runtime / `20.02 GiB` w/ EGL** | Zero duplicate weights; fits full sim + 1+1 on 1 GPU |
| **Thinker Speed / Actor `_FixedAction`** | `~100 tok/s` / `60.7 ms` | **`418.3 tok/s` (`4.18×`)** / **`60.7 ms`** | `11.83 ms/step`, `4.95` accepted tok/step |
| **`1.0×` Closed-Loop (`n=12`: 8 canon + 4 puzzles)** | TTS `30.59 s`, opening `1,680 / 3,100 ms` | **`9/12 (75.0%: 8/8 canon, 1/4 puzzle)`**, TTS **`26.79 s`** | `7/8` canon w/ `0` underflows (`30.1–30.3 Hz`), opening **`306–520 / 1,198–1,912 ms`**, slack slices `436 → 173` (`2.52×` fewer) |
| **`1.5×` Closed-Loop (`n=12`: 8 canon + 4 puzzles)** | `7/12 (58.3%, 0/4 puzzle)`, `461.2 s` wall | **`9/12 (75.0%: 7/8 canon, 2/4 puzzles)`**, `378.8 s` | Canon **`44.90 Hz`**, underflows **`16.83%`** (vs TRT-LLM `98.45%`), slack slices `842 → 278` (`3.03×` fewer), `-17.9%` wall |

### 4. `1.0×` Baseline & Why `O(1)` GDN State Transfer Matters (`v0.4.0` Preserved)

| Engine / Mode (`policy-nvfp4`, `1.0×` Realtime) | `spell_bair_s0` Paced / B2B | **30-ep `abc-sim` SR** | **Server P50 (Hz)** | **Mid-Ep Stall** | **Live GDN Sync** |
|---|---:|---:|---:|---:|---:|
| **Official `TensorRT-LLM NVFP4`** (`1.3.0rc25`, 1-GPU) | `95.77 / 95.27 ms` | **`26/30 (86.7%)`** | `97.49 ms` (`10.26 Hz`) | `885.8 / 1,901.3 ms` | N/A |
| **`Ora-Ora v0.4.0` Strict `W8A16`** (2-GPU `1+1`) | **`49.71 / 54.69 ms` (`20.11 Hz`)** | **`26/30 (86.7%)`** | **`54.17 ms` (`18.46 Hz`, `1.80×`)** | **`0.0 / 0.0 ms`** | **`153/153` (`0.39 / 1.43 ms`)** |
| **`Ora-Ora v0.4.0` Opt-In `W8A8`** (`--fast-w8a8-prefill`) | **`44.82 / 49.08 ms` (`22.31 Hz`)** | `21/30 (70.0%)` | **`49.77 ms` (`20.09 Hz`, `1.96×`)** | **`0.0 / 0.0 ms`** | **`155/155` (`0.39 / 1.43 ms`)** |

![Task completions by 60 and 30 seconds for five systems](docs/assets/gdn_ablation_150ep.svg)

Without sharing the Actor’s live GDN state, the FP8 text-only baseline completed only **9/30 (30.0%)** episodes with
**26.85%** empty Thinker plans. Sharing live GDN state raises FP8 SGLang to **23/30 (76.7%)** (`<=30s: 14/30`,
`0.0%` empty plans, `164/164` pinned-SHM imports), and `Ora-Ora` (`DirectActor` strict `W8A16` + pinned-SHM GDN)
reaches **`26/30 (86.7%)`** at `1.0×` (`18.46 Hz`) and **`12/12 (100.0%)`** at `1.5×` & `2.0×` (`34.74–42.49 Hz`) with **`0.0 ms`** mid-episode stall.

## Documentation

- [Installation and overlay removal](docs/INSTALLATION.md)
- [Architecture and GDN state transfer](docs/ARCHITECTURE.md)
- [Benchmark summary and kernel verification](docs/RESULTS.md)
- [Release changelog](CHANGELOG.md)
- [Agent quick reference](llms.txt) and [Ora-Ora skill](skills/ora-ora/SKILL.md)
- [Contributing and testing](CONTRIBUTING.md)

## Acknowledgements

Ora-Ora is an independent community project building on [Amazon-FAR/Ora](https://github.com/amazon-far/Ora) (Apache-2.0),
[SGLang](https://github.com/sgl-project/sglang) (Apache-2.0), and [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (Apache-2.0).

## License & Citation

Licensed under [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
See [CITATION.cff](CITATION.cff) for citation metadata.

```bibtex
@software{rong2026ora_ora,
  title   = {Ora-Ora: Disaggregated Thinker-Actor Serving for Reasoning-Action Models},
  author  = {Rong, Shuo},
  year    = {2026},
  url     = {https://github.com/ShawRong/ora-ora},
  license = {Apache-2.0}
}
```

---

<p id="merry-christmas" align="center">
  <img src="docs/assets/holiday_tree.svg" alt="Merry Christmas from Ora-Ora" width="500"/>
</p>
