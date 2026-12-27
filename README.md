<div align="center">

<img src="docs/assets/hero_banner.png" alt="Ora-Ora: Disaggregated Thinker–Actor Serving for Reasoning-Action Models" width="100%"/>

<br/>

<p>
  <a href="pyproject.toml"><img src="docs/assets/badges/version.svg" alt="Release: v0.4.0" height="24"/></a>
  <a href="LICENSE"><img src="docs/assets/badges/license.svg" alt="License: Apache-2.0" height="24"/></a>
  <a href="pyproject.toml"><img src="docs/assets/badges/python.svg" alt="Python 3.12+" height="24"/></a>
  <a href="#merry-christmas"><img src="docs/assets/badges/holiday.svg" alt="Merry Christmas: Dec 25, 2026" height="24"/></a>
</p>

</div>

# Ora-Ora

**Ora-Ora** serves Amazon FAR’s `Ora-FP8` and `Ora-NVFP4` reasoning-and-action models on NVIDIA RTX 5090 (`sm_120a`).
The Actor keeps streaming robot actions while the Thinker replans asynchronously, exchanging a fixed **51.51 MB**
Gated DeltaNet (GDN) recurrent-state snapshot over pinned shared memory in `O(1)` time regardless of context length.

**v0.4.0 Headline (Same RTX 5090, Same `policy-nvfp4 + dflash2-nvfp4` Checkpoint):**
- **Matches Official `TensorRT-LLM NVFP4` Closed-Loop Accuracy (`26/30 = 86.7%`)** on canonical 30-episode `abc-sim` (`suite1`, `--sim-clock realtime`), while running **`1.80×` faster** (**`54.17 ms` vs `97.49 ms`** Server P50) with **`0.0 ms` mid-episode think stall** (eliminating TRT-LLM’s **`885.8 ms` mean / `1,901.3 ms` max** planning freeze) and **`153/153` (`100%`)** pinned-SHM GDN sync (`0.39 ms` export / `1.43 ms` import).
- **9 Strict-Lossless SM120 Kernels (Flagship `W8A16` Default):** `DirectActor` reaches **`49.71 ms` Paced (`20.11 Hz`)** / **`54.69 ms` B2B (`18.29 Hz`)** on `spell_bair_s0` (**`1.74×–1.92×`** vs official TRT-LLM’s `95.27 / 95.77 ms`). Explicit opt-in `W8A8` (`--fast-w8a8-prefill`) reaches **`44.82 ms` Paced (`22.31 Hz`)** / **`49.08 ms` B2B (`20.37 Hz`)**.

> A paper and technical blog post covering the state-transfer experiments, serving architecture, and SM120 kernels are in preparation.

![Ora-Ora v0.4.0 vs official TensorRT-LLM NVFP4 on RTX 5090](docs/assets/ora_ora_slogan.svg)

## Key Contributions

- **Disaggregated Thinker–Actor with `O(1)` GDN State Transfer.** The Actor owns the live 24-layer GDN state (**51.51 MB**, independent of context length) and exports it over a pipelined pinned shared-memory ring (`1.78 ms` default / `63.55 ms` chunk-hashed; `0.39 ms` export + `1.43 ms` import in live `abc-sim`, no NVLink or P2P required). FP8 and NVFP4 share the exact same snapshot layout, enabling hetero-precision pairs (`NVFP4 Actor + FP8 Thinker`).
- **9 Packaged SM120 (`sm_120a`) Kernels — Strict `W8A16` Flagship Default.** Covers the full Ora forward pass: strict bit-exact `w4a4_decode_sm120` & tail-balanced CuTe-DSL `w4a4_prefill_sm120`, `w8a16_decode_sm120` (single + dual-projection), strict lossless `w8a16_prefill_sm120` (and opt-in `w8a8_prefill_fp16acc_sm120`), strict-BF16 `vit_w16a16_sm120`, 24-layer `gdn_sm120`, fused inter-layer `wave3_epilogue_norm_sm120` (`-1.42 ms`, 480 launches cut/turn), and strict-lossless 8-layer `attn_sm120` (`-1.02 to -1.21 ms`, 182 launches cut/turn).
- **Persistent Conditional Action Graph (`M=4` + Post-Response `LazySuffix` + In-Graph Anti-Stall).** `DirectActor` executes a single-sync persistent CUDA Graph with zero-weight `TemporalRepeat` verification (`M=4`), hides `4.4–5.1 ms` of suffix KV/GDN commits behind robot control slack, aligns `max_text_tokens=2048` with upstream, and runs zero-overhead in-graph `prevent_repeats` + `adaptive_action_temperature` (`base=0.05`) matching upstream `serve.py`.
- **Zero-Copy Observation & Multi-GPU Vision Extensions.** `DirectShmClient` cuts host-to-Actor observation transport to **`0.195 ms`** (`-12.3 ms` E2E vs WS+JPEG), and the zero-GIL `2+1` camera-parallel `VisionPeer` over pinned SHM + `AF_UNIX` cuts ViT latency from **`13.39 → 9.15 ms`** (`-4.25 ms`, `0.0 ms` Thinker GIL).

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
| `oh-my-gah` (flagship 9-kernel) | `DirectActor` (pairs/single-GPU), **strict lossless `W8A16`** | `--fast-w8a8-prefill` or `mixed_prefill_w8a8: true` | Zero-weight `TemporalRepeat` (`M=4`) |

For live GPU serving, follow [docs/INSTALLATION.md](docs/INSTALLATION.md) to set up upstream Ora, export `ORA_REPO_DIR`, and download checkpoints.

```bash
ora-ora install-overlay --ora-root "$ORA_REPO_DIR"
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --check
ora-ora doctor --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml

# Flagship 2-GPU 1+1 (9-kernel DirectActor strict W8A16 + NVFP4 Thinker):
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml

# Opt-in W8A8 prefill (44.82 ms Paced / 22.31 Hz; trade-off noted in Benchmarks below):
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml --fast-w8a8-prefill

# Hetero-precision 1+1 (9-kernel NVFP4 DirectActor + FP8 Thinker over pinned_shm):
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_mixed_nvfp4_fp8.yaml --actor-runner direct_actor
```

### Shared-weight single GPU & `1+N` robot fleets

```bash
ora-ora serve --profile oh-my-gah --config configs/single_gpu_shared_1plus1_nvfp4.yaml --dry-run
ora-ora serve --profile ordinary --config configs/fleet_1plus2_nvfp4.yaml --dry-run
```

- **One 32 GB GPU (`SingleGpuDualRole`):** Shares one copy of NVFP4 weights with separate KV/GDN slots (**13.87 GiB** peak VRAM, **42 µs** D2D GDN copy, **10.58 Hz** effective rate). Drive via `DualRoleConfig.from_yaml(path)` in Python.
- **One Thinker, `N` robots (`MultiActorHub`):** Private Actor sessions and serialized Thinker over `pinned_shm` (**7.13 Hz** aggregate across 2 robots, **0.0 ms** mid-episode stall, **14/14** byte-exact snapshots).

## Thinker–Actor Architecture

![One Actor and one Thinker share a fixed-size GDN snapshot](docs/assets/architecture_1plus1.svg)

In a two-GPU pair, Actor and Thinker expose independent WebSocket endpoints coordinated by
[`BoundedWaitCoordinator`](ora_ora/coordinator/bounded_wait.py) and [`StalenessPhaseGate`](ora_ora/coordinator/phase_gate.py).
Opening plans run synchronously (`sync_opening_think: true`), while mid-episode replans run asynchronously (`w_wait_ms: 0.0`)
using the live 51.51 MB `pinned_shm` GDN ring. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design.

## RTX 5090 Benchmarks

All measurements below were collected on NVIDIA RTX 5090 GPUs (`sm_120a`, CUDA 13.0) using official frozen
`policy-nvfp4` + `dflash2-nvfp4` (and `policy-fp8` + `dflash2-fp8`) weights. See [docs/RESULTS.md](docs/RESULTS.md)
for full per-task breakdowns, kernel verification receipts, and SGLang baselines.

### 1. Apples-to-Apples vs Official `TensorRT-LLM NVFP4` (Same RTX 5090 & Checkpoint)

#### 80-Turn `spell_bair_s0` Action Replay (79 Steady Turns)

| Engine (`policy-nvfp4`, `spell_bair_s0`) | Paced (`10 ms`) P50 / Mean (Hz) | B2B (`0 ms`) P50 / Mean (Hz) | Speedup vs Official TRT-LLM |
|---|---:|---:|---:|
| **Official `TensorRT-LLM NVFP4`** (`1.3.0rc25`, strict `W8A16`) | `95.77 / 95.61 ms` (`10.44 Hz`) | `95.27 / 95.16 ms` (`10.50 Hz`) | `1.00×` |
| **`Ora-Ora v0.4.0` Strict `W8A16`** (flagship default, 9 SM120 kernels) | **`49.71 / 47.18 ms` (`20.11 Hz`)** | **`54.69 / 52.50 ms` (`18.29 Hz`)** | **`1.74×–1.92×`** |
| **`Ora-Ora v0.4.0` Opt-In `W8A8`** (`--fast-w8a8-prefill`, 9 SM120 kernels) | **`44.82 / 41.98 ms` (`22.31 Hz`)** | **`49.08 / 46.63 ms` (`20.37 Hz`)** | **`1.94×–2.14×`** |

#### Canonical 30-Episode `abc-sim` `suite1` Closed-Loop (`--sim-clock realtime`)

Six tasks × five matched seeds (`spell_abc`, `spell_cat`, `spell_bair`, `count_three_into_opaque_box`,
`reasoning_pnp_equation_completion`, `reasoning_pnp_maximize_number`):

| Engine / Mode | **SR / 30 (`<=45s`)** | **Canonical 20 / Puzzles 10** | **Server P50 (Hz)** | **WS+JPEG P50** | **Mid-Ep Think Stall (Mean / Max)** | **Live GDN Sync (Exp / Imp)** |
|---|---:|---:|---:|---:|---:|---:|
| **Official `TensorRT-LLM NVFP4`** (1-GPU unified) | **`26/30 (86.7%)`** (`26`) | `20/20` / `6/10` | `97.49 ms` (`10.26 Hz`) | `100.53 ms` | `885.8 / 1,901.3 ms` | N/A |
| **`Ora-Ora v0.4.0` Strict `W8A16`** (flagship default) | **`26/30 (86.7%)`** (`26`) | `18/20` / **`8/10`** | **`54.17 ms` (`18.46 Hz`, `1.80×`)** | **`58.56 ms`** | **`0.0 / 0.0 ms`** | **`153/153 (100%)`** (`0.39 / 1.43 ms`) |
| **`Ora-Ora v0.4.0` Opt-In `W8A8`** (`--fast-w8a8-prefill`) | `21/30 (70.0%)` (`21`) | `18/20` / `3/10` | **`49.77 ms` (`20.09 Hz`, `1.96×`)** | **`54.66 ms`** | **`0.0 / 0.0 ms`** | **`155/155 (100%)`** (`0.39 / 1.43 ms`) |

*Closed-loop `abc-sim` above ran 7-kernel `DirectActor` (`1cd2402`) with `0` errors and `0` CUDA errors on both modes.
**Why `W8A16` is the flagship default:** `W8A8` matches `W8A16` identically on the 20 canonical-camera episodes (`18/20`)
at `49.77 ms`, but FP8 activation quantization degrades out-of-distribution `798`-token puzzle cameras (`8/10 → 3/10`).
Strict `W8A16` preserves full `26/30 (86.7%)` accuracy—matching official TRT-LLM—while 9-kernel `v0.4.0` brings strict
`W8A16` down to **`49.71 ms` Paced (`20.11 Hz`)**.*

### 2. Why `O(1)` GDN State Transfer Matters (150-Episode Causal Ablation)

![Task completions by 60 and 30 seconds for five systems](docs/assets/gdn_ablation_150ep.svg)

Without sharing the Actor’s live GDN state, the FP8 text-only baseline completed only **9/30 (30.0%)** episodes with
**26.85%** empty Thinker plans. Sharing live GDN state raises FP8 SGLang to **23/30 (76.7%)** (`<=30s: 14/30`,
`0.0%` empty plans, `164/164` pinned-SHM imports), and `Ora-Ora v0.4.0` (`DirectActor` strict `W8A16` + pinned-SHM GDN)
reaches **`26/30 (86.7%)`** at **`18.46 Hz`** closed-loop with **`0.0 ms`** mid-episode stall.

## Documentation

- [Installation and overlay removal](docs/INSTALLATION.md)
- [Architecture and GDN state transfer](docs/ARCHITECTURE.md)
- [Benchmark summary and 9-kernel verification](docs/RESULTS.md)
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
