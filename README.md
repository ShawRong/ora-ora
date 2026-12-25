<div align="center">

<img src="docs/assets/hero_banner.png" alt="Ora-Ora: Disaggregated Thinker–Actor Serving for Reasoning-Action Models" width="100%"/>

<br/>

<p>
  <a href="pyproject.toml"><img src="docs/assets/badges/version.svg" alt="Release: v0.3.0" height="24"/></a>
  <a href="LICENSE"><img src="docs/assets/badges/license.svg" alt="License: Apache-2.0" height="24"/></a>
  <a href="pyproject.toml"><img src="docs/assets/badges/python.svg" alt="Python 3.12+" height="24"/></a>
  <a href="#merry-christmas"><img src="docs/assets/badges/holiday.svg" alt="Merry Christmas: Dec 25, 2026" height="24"/></a>
</p>

</div>

# Ora-Ora

**Ora-Ora** is a disaggregated Thinker–Actor serving engine for hybrid recurrent reasoning-and-action models (such as Amazon FAR's `Ora-FP8` and `Ora-NVFP4`). Instead of freezing robot control during long reasoning chains, Ora-Ora decouples asynchronous **Slow-Thinker** planning from continuous **Fast-Actor** control—designed to scale across flexible topologies from `1+1` pairs to multi-Actor `1+N` fleets.

**Why fast-forward recurrent state instead of passing text alone?** Passing only text leaves the Thinker blind to the Actor's live recurrent dynamics, dropping 60 s closed-loop task success to **9/30 (30.0%)**. Because every prior plan is already injected into the Actor, the Actor's live 24-layer Gated DeltaNet (GDN) state (`51.51 MB`) is a strict causal superset of the Thinker's prior state; copying that snapshot into the Thinker before each replan—without pausing control—restores task success to **23/30 (76.7%)** while increasing ≤30 s fast completions from **9/30** (unoptimized `Ora-FP8` with file transfer) to **14/30–15/30**.

> **Paper & Technical Blog (In Progress):** An accompanying technical blog post and research paper detailing the GDN state-synchronization ablation, disaggregated serving architecture, and GPU kernel stack are currently in preparation.

![Ora-Ora serving profiles and measured action rates](docs/assets/ora_ora_slogan.svg)

**New in v0.3.0** · DirectActor reached **62.75 ms P50** on RTX 5090. A shared-weight
Thinker–Actor pair ran on one 32 GB card, and a single Thinker served two robots with
isolated state. [See the measurements and verification counts](docs/RESULTS.md).

## Key Contributions

- **Asynchronous Disaggregated Thinker–Actor Architecture.** Decouples slow long-horizon reasoning (**Slow-Thinker**) from high-frequency control (**Fast-Actor**), eliminating mid-episode thinking stalls while unlocking per-role precision (e.g., `Ora-NVFP4` Actor + `Ora-FP8` Thinker), per-role speculation, and flexible `1+1 → 1+N` scaling.
- **Causal `O(1)` GDN State Synchronization & Bounded-Wait Coordination.** Copies the Actor's live 24-layer GDN state (`51.51 MB`, constant `O(1)` in context length) into the Thinker before each replan—restoring closed-loop task success from **9/30** (text-only) to **23/30**—while the [coordinator](docs/ARCHITECTURE.md) bounds Actor waiting and validates late plans.
- **Dual-role speculation.** The Thinker uses `Ora-DFlash2` for text. The Actor can verify five proposed action tokens in one `M=5` pass with exact GDN rollback. Since v0.2.0, the preview includes the zero-weight `TemporalRepeat` drafter.
- **Pipelined `Pinned-SHM` State Ring (`137×–141×` Live).** A 4-chunk host-pinned shared-memory ring overlaps D2H and H2D DMA transfers across GPUs without requiring NVLink/P2P, cutting live `51.51 MB` snapshot transfer from `234.1–234.8 ms` to **`1.66–1.71 ms`** (`0.24 ms` Actor stall; `1.44 ms` / `154×` in standalone two-process ring microbenchmarks).
- **Graph-Verified SM120 Kernel Dispatch & GPU Vision/Action Decoding.** Static shape- and precision-specific dispatch (`Split-K W8A16` + graph-only `cute-dsl`), FA4 Vision CUDA Graph, in-process GPU FP32 CUDA-Graph FSQ decoding (`0.237 ms` vs. CPU multiprocessing), and a 4,102-row FSQ sub-vocabulary action head.

## Quickstart

From the repository root with Python 3.12 or newer, inspect both profiles on CPU.

```bash
python3 -m pip install -e ".[serve]"
ora-ora doctor
ora-ora serve --profile ordinary --config configs/pair_2gpu_nvfp4.yaml --dry-run
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_nvfp4.yaml --dry-run
```

| Serving profile | Prefill | Actor speculation |
|---|---|---|
| `ordinary` (default) | W8A16 with official FP8 or NVFP4 weights | Disabled |
| `oh-my-gah` (preview) | W8A8, which may change outputs | Off unless explicitly enabled |

Each dry run prints JSON to stdout and sends notices to stderr. The serving profile
selects runtime settings. The YAML `profile` identifies the deployment topology.

For live serving, follow the [installation guide](docs/INSTALLATION.md) to set up
upstream Ora, export `ORA_REPO_DIR` and download the matching checkpoints.
The overlay is reversible.

```bash
ora-ora install-overlay --ora-root "$ORA_REPO_DIR"
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --check
ora-ora doctor --config configs/pair_2gpu_nvfp4.yaml
ora-ora serve --config configs/pair_2gpu_nvfp4.yaml
```

### DirectActor preview

Both of these NVFP4 configs enable zero-weight `TemporalRepeat`. The [single-GPU Actor](configs/single_gpu_actor_oh_my_gah_nvfp4.yaml)
uses DirectActor by default. The [two-GPU pair](configs/pair_2gpu_oh_my_gah_nvfp4.yaml) defaults to SGLang.
Use `--actor-runner direct_actor` for one action-only client with a separate SGLang Thinker.
Run one command at a time after setup, or append `--dry-run` to inspect the plan.

```bash
ora-ora serve --profile oh-my-gah --config configs/single_gpu_actor_oh_my_gah_nvfp4.yaml
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml --actor-runner direct_actor
```

Add `--no-fast-w8a8-prefill` for W8A16 prefill. Other preview kernels remain enabled.
For real robots, start with lossless `--profile ordinary` and validate preview settings in simulation.

After stopping the servers, restore Ora with `ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --uninstall`.

### Shared weights and robot fleets (v0.3.0)

```bash
ora-ora serve --profile oh-my-gah --config configs/single_gpu_shared_1plus1_nvfp4.yaml --dry-run
ora-ora serve --profile ordinary --config configs/fleet_1plus2_nvfp4.yaml --dry-run
```

- **One GPU, one worker.** Load the [shared configuration](configs/single_gpu_shared_1plus1_nvfp4.yaml)
  with `DualRoleConfig.from_yaml(path)` and pass it to [`SingleGpuDualRole`](ora_ora/serving/single_gpu_dual_role.py)
  in your Python control loop. The CLI prints a plan only. The worker uses `oh-my-gah` with W8A8.
- **One Thinker, multiple robots.** The [fleet configuration](configs/fleet_1plus2_nvfp4.yaml)
  uses one Actor service with two private sessions and one serialized Thinker.
  Omit `--dry-run` to launch the services. The client drives [`MultiActorHub`](ora_ora/coordinator/multi_actor_hub.py)
  with per-robot observations and transfer receipts. Both profiles support this plan.

## Thinker–Actor architecture

![One Actor and one Thinker share a fixed-size GDN snapshot](docs/assets/architecture_1plus1.svg)

In a two-process pair, the roles expose separate WebSocket endpoints. The [coordinator](docs/ARCHITECTURE.md)
limits how long the Actor waits and checks late plans before applying them.
The shared-memory ring transfers 51.51 MB per snapshot, even for long contexts.
Use `--transport auto` to select the `pinned_shm` ring or `--transport ogdn1_file`
to exchange snapshots through files in a shared directory.
FP8 and NVFP4 use the same state layout, so the [mixed configuration](configs/pair_2gpu_mixed_nvfp4_fp8.yaml)
can run the Actor in NVFP4 and the Thinker in FP8.

Single-GPU deployments are also first-class:
- **1× GPU Fast-Actor acceleration**: **1.60×** faster on `Ora-FP8` (`209.7 → 131.1 ms` P95) and **1.18×** faster on lossless `Ora-NVFP4` (`141.2 → 119.5 ms` P95; up to **1.35×–1.52×** with `TemporalRepeat`), via [configs/single_gpu_actor_nvfp4.yaml](configs/single_gpu_actor_nvfp4.yaml).
- **1× GPU Unified Monolithic**: **1.08×** higher effective rate (`3.87 → 4.19 Hz`, `-18.5 ms` P95 per action turn on `Ora-FP8`), with an experimental NVFP4 config at [configs/single_gpu_full_nvfp4.yaml](configs/single_gpu_full_nvfp4.yaml).
- The experimental [two-process `1+1` pair](configs/pair_1gpu_colocated_nvfp4.yaml)
  ran out of memory on a 32 GB RTX 5090. Use the [shared worker](configs/single_gpu_shared_1plus1_nvfp4.yaml)
  to keep one copy of the weights on that card.

## RTX 5090 benchmarks

All measurements were collected on RTX 5090 (`sm_120a`, CUDA 13.0); see [docs/RESULTS.md](docs/RESULTS.md) for full breakdowns and version history.

### Serving latency

| Deployment | Action P50 / P95 | **Max Gap** | **Mid-Episode Think Stall** | Live GDN | **Rate (Hz)** |
| :--- | :---: | ---: | ---: | ---: | ---: |
| 1-GPU unified (`Ora-FP8`, baseline) | 206.4 / 215.6 ms | 1,095.7 ms | 3,787.8 ms | N/A | **3.87 Hz** |
| **Ora-Ora `1+1` SGLang** (`NVFP4 / FP8` mixed) | **116.9 / 118.4 ms** | **~119 ms** | **0.0 ms** | **1.66 ms** | **7.90 Hz** (`2.04×`) |
| **Ora-Ora 1-GPU Shared-Weight `1+1`** (`13.87 GiB`) | **77.8 / 110.6 ms** | **137.8 ms** (`-87.4%`) | Interleaved | **0.042 ms** (D2D) | **10.58 Hz** (`2.73×`) |
| **Ora-Ora DirectActor** (`NVFP4`, lossless `W8A16`) | **71.5 / 73.5 ms** | — | **0.0 ms** (`1+1`) | **1.7 ms** (ring) | **13.99 Hz** (`2.93×` vs FP8) |
| **Ora-Ora DirectActor** (`NVFP4`, `--profile oh-my-gah`) | **62.8 / 64.9 ms** | **84.7 ms** (`1+1`) | **0.0 ms** (`1+1`) | **1.7 ms** (ring) | **15.94 Hz** (`3.34×` vs FP8) |

- **Bit-exact DirectActor parity**: Both DirectActor modes match **400/400 tokens**, **80/80 FP32 actions** (`cos = 1.0`), and **80/80 GDN snapshots** (`51.51 MB` byte-for-byte) while cutting stream synchronizations from `9.5 → 1` per turn.
- **Single-GPU & `1+N` fleet isolation**: Shared-weight `1+1` fits on one 32 GB GPU (`13.87 GiB`, `140/140` SHA-256 checks clean); live `1+2` fleet serving (`spell_bair` + `spell_cat` sharing one Thinker) verified **14/14 byte-exact snapshots** (`721.16 MB`) with `0.0 ms` think stall and zero cross-robot bleed.

### Component & kernel speedups

![Actor and Thinker latency before and after optimization](docs/assets/sm120_profile_and_kernels.svg)

| Subsystem | Baseline | **Optimized** | **Speedup** |
| :--- | ---: | ---: | ---: |
| **`O(1)` GDN State Sync** (`51.51 MB`, `100%` match) | 234.1–234.8 ms | **1.66–1.71 ms** (2-GPU) / **0.042 ms** (1-GPU D2D) | **137×–141×** / **5,500×** |
| **Fast-Actor `Ora-NVFP4` DirectActor** (`TemporalRepeat`) | 137.68 ms P50 | **71.46 ms** *(W8A16)* / **62.75 ms** *(W8A8)* | **1.93× / 2.19×** |
| **Fast-Actor `Ora-FP8`** (1-GPU SGLang, P95) | 209.66 ms (`4.72 Hz`) | **131.07 ms (`7.23 Hz`)** | **1.60×** (`-78.6 ms`) |
| **Packaged SM120 Kernels** (`ora_ora/kernels/`, 0 `memcheck` errors) | 18.81 ms ViT / 20.3 ms mixed | **12.75 ms** FP8 ViT · **−1.71 ms** Fused Norm+NVFP4 (`117/117` exact) · **12.67 ms** Dual-Pass FP8 (`2.2×–4.6×` @ `M=16..128`) · **11.57 ms** 3-Term NVFP4 | **1.48×–4.62×** |
| **Slow-Thinker `Ora-FP8` / `Ora-NVFP4`** (`DFlash2`, P50) | 198.9 / 153.2 ms | **181.7 / 125.6 ms** | **1.09× / 1.22×** |

### Closed-loop simulation

Real-time `abc-sim` across **6 multi-step manipulation tasks × 5 matched seeds** (`spell_abc`, `spell_cat`, `spell_bair`, `count_three_into_opaque_box`, `reasoning_pnp_equation_completion`, `reasoning_pnp_maximize_number`; 60 s horizon). Median TTS covers succeeding episodes; empty-think rates count executed Thinker calls.

![Task completions by 30 and 60 seconds](docs/assets/gdn_ablation_120ep.svg)

| System (`n = 30` matched task-seeds) | Overall SR (`≤60 s`) | **Fast SR (`≤30 s`)** | Median TTS | Empty-Think | Live GDN |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Ora-FP8` baseline (text only, no GDN sync) | 9 / 30 (30.0%) | 4 / 30 (13.3%) | 40.74 s | 26.85% | — |
| `Ora-FP8` baseline (file GDN sync) | 23 / 30 (76.7%) | 9 / 30 (30.0%) | 32.47 s | 0.54% | 302.1 ms |
| **Ora-Ora** (`--profile ordinary`, lossless `Ora-NVFP4`) | 23 / 30 (76.7%) | **15 / 30 (50.0%)** | **27.56 s** | 0.51% | 1.71 ms (`98.8%`) |
| **Ora-Ora** (`--profile oh-my-gah`, `Ora-NVFP4`) | **25 / 30 (83.3%)** | 13 / 30 (43.3%) | 29.75 s | **0.00%** (`0/186`) | **156/156 (`100%`)** |

## Roadmap

| Release | Status | Key Milestones |
| :--- | :---: | :--- |
| **`v0.1.0`** (`--profile ordinary`) | ✅ **Shipped** | 2× RTX 5090 `1+1` disaggregated serving, `O(1)` `1.7 ms` `Pinned-SHM` GDN ring, SM120 static kernel dispatch, FA4 Vision CUDA Graph, GPU FSQ decode, reversible `ora-ora install-overlay`, 30-ep closed-loop verification (`Ora-FP8 23/30`, `Ora-NVFP4 23/30`), and `--profile oh-my-gah` preview entry point. |
| **Paper & Technical Blog** | 📝 **In Progress** | Technical blog post and research paper covering GDN state-synchronization ablations, disaggregated Thinker–Actor serving, and GPU kernel design. |
| **`v0.2.0`** (`--profile oh-my-gah`) | ✅ **Shipped** | DirectActor, LazySuffix, zero-weight TemporalRepeat, SM120 vision, fused normalization and low-precision kernels, and 30-episode NVFP4 closed-loop evaluation. |
| **`v0.3.0`** | ✅ **Shipped** | Sub-63 ms DirectActor P50 with bit-exact replay, shared-weight `1+1` on one 32 GB GPU, and `1+N` scheduling verified with two robots. |

## Call for Contributions

We welcome contributions from the robotics, embodied AI, and GPU systems communities—see [CONTRIBUTING.md](CONTRIBUTING.md) and jump into any of these areas:

- **Multi-Architecture Kernel Profiles**: Add verified static dispatch tables (`dispatch_<arch>.json`) for **Hopper (`sm_90`)**, **Ada (`sm_89`)**, and **Blackwell Datacenter (`sm_100` / B200)**.
- **`1+N` Fleet Scheduling & Embodiment Adapters**: Multi-Actor routing, batched Thinker load balancing, and real-robot embodiment connectors (YAM, ALOHA, Franka, LeRobot, etc.).
- **Heterogeneous Actor/Thinker Runtimes**: Benchmark additional single-process Fast-Actor runners with batched SGLang Slow-Thinkers over the framework-agnostic `51.51 MB` GDN state ring.
- **Custom Embodiment MTP Drafters**: Open distillation recipes and OOD acceptance benchmarks for community robot datasets.

## Documentation

- [Installation and overlay removal](docs/INSTALLATION.md)
- [Architecture and GDN state transfer](docs/ARCHITECTURE.md)
- [Benchmark summary](docs/RESULTS.md)
- [Agent quick reference](llms.txt) and [Ora-Ora skill](skills/ora-ora/SKILL.md)
- [Contributing and testing](CONTRIBUTING.md)

## Acknowledgements

Ora-Ora is an independent community project. It builds on the following projects.

- [Amazon-FAR/Ora](https://github.com/amazon-far/Ora) (Apache-2.0) — model architecture, checkpoints, and streaming serving foundation
- [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0) — high-throughput inference runtime
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (Apache-2.0) — GPU kernel primitives

## License

Licensed under the [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Citation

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
