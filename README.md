<div align="center">

<img src="docs/assets/hero_banner.png" alt="Ora-Ora: Disaggregated Thinker–Actor Serving for Reasoning-Action Models" width="100%"/>

<br/>

<p>
  <a href="pyproject.toml"><img src="docs/assets/badges/version.svg" alt="Release: v0.3.1" height="24"/></a>
  <a href="LICENSE"><img src="docs/assets/badges/license.svg" alt="License: Apache-2.0" height="24"/></a>
  <a href="pyproject.toml"><img src="docs/assets/badges/python.svg" alt="Python 3.12+" height="24"/></a>
  <a href="#merry-christmas"><img src="docs/assets/badges/holiday.svg" alt="Merry Christmas: Dec 25, 2026" height="24"/></a>
</p>

</div>

# Ora-Ora

**Ora-Ora** serves Amazon FAR’s `Ora-FP8` and `Ora-NVFP4` reasoning-and-action models.
The Actor keeps sending actions while the Thinker plans the next step. One Thinker
can serve a single Actor or coordinate multiple robots with separate session state.

**Why share recurrent state?** In closed-loop simulation, the text-only FP8 baseline
completed **9/30** episodes by 60 s. Sending the Actor’s live Gated DeltaNet (GDN)
state to the Thinker before replanning raised that result to **23/30** with file transfer.
With shared-memory transfer, FP8 and lossless NVFP4 completed **14/30** and **15/30**
episodes by 30 s. The NVFP4 preview completed **25/30** by 60 s.

> A paper and technical blog post covering the state-transfer experiments, serving architecture and GPU kernels are in preparation.

![Ora-Ora serving profiles and measured action rates](docs/assets/ora_ora_slogan.svg)

**v0.3.1** · Standalone DirectActor reached **56.77 ms P50 / 58.88 ms P95 (17.61 Hz)** with strict W8A8
and **70.63 ms P50 (14.16 Hz)** with lossless W8A16 on RTX 5090 (strict BF16 ViT, `vit_fp8: false`) using
four new SM120 kernels (`w4a4_decode_sm120`, `w4a4_prefill_sm120`, `w8a16_decode_sm120`,
`w8a8_prefill_fp16acc_sm120`), and the two-GPU `oh-my-gah` pair now defaults to DirectActor.
[See the measurements and verification counts](docs/RESULTS.md).

## Key Contributions

- **Asynchronous planning.** The [coordinator](docs/ARCHITECTURE.md) bounds how long the Actor waits and checks late plans before applying them. Each role can use its own precision.
- **Fixed-size state transfer.** The Actor sends 51.51 MB across 24 GDN layers regardless of context length. A four-chunk pinned shared-memory ring overlaps transfers between GPUs without requiring NVLink or peer access. Live transfers took **1.66–1.71 ms** with about **0.24 ms** of Actor stall. A separate two-process ring microbenchmark measured 1.44 ms (154×).
- **Speculative decoding.** The SGLang Thinker uses Ora-DFlash2 for text. Action-only Actors default to zero-weight `TemporalRepeat`, which proposes tokens from the previous action for target verification. DirectActor supports exact GDN rollback.
- **SM120 kernels.** Ora-Ora ships strict-precision RTX 5090 (`sm_120a`) kernels for W4A4 NVFP4 small-M decode and tail-balanced CuTe-DSL prefill, W8A16 FP8 single and fused dual-projection decode, and single-pass W8A8 FP8-FP16-acc prefill with K-tile FP32 promotion, alongside strict BF16 FA4 vision CUDA Graphs, FP32 FSQ decoding (0.237 ms), and a 4,102-row action head.

## Quickstart

From the repository root with Python 3.12 or newer, inspect both profiles on CPU.

```bash
python3 -m pip install -e ".[serve]"
ora-ora doctor
ora-ora serve --profile ordinary --config configs/pair_2gpu_nvfp4.yaml --dry-run
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_nvfp4.yaml --dry-run
```

| Serving profile | Prefill | Action-only drafting |
|---|---|---|
| `ordinary` (default) | W8A16 with official FP8 or NVFP4 weights | Zero-weight TemporalRepeat enabled by default |
| `oh-my-gah` (preview) | W8A8, which may change outputs | Zero-weight TemporalRepeat enabled by default |

Each dry run prints JSON to stdout and sends notices to stderr. The serving profile
selects runtime settings. The YAML `profile` identifies the deployment topology.

SGLang uses the matching official DFlash2 checkpoint to verify proposals.
TemporalRepeat needs no separate learned drafter. Use `--no-temporal-repeat` or set
`actor.mtp_drafter.enabled` to `false` in YAML to disable Actor drafting.
Learned Actor drafters require SGLang, `--profile oh-my-gah` and `--mtp-drafter PATH`.

For live serving, follow the [installation guide](docs/INSTALLATION.md) to set up
upstream Ora, export `ORA_REPO_DIR` and download the matching checkpoints.
After stopping the servers, follow the [overlay removal steps](docs/INSTALLATION.md#restore-upstream-ora).

```bash
ora-ora install-overlay --ora-root "$ORA_REPO_DIR"
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --check
ora-ora doctor --config configs/pair_2gpu_nvfp4.yaml
ora-ora serve --config configs/pair_2gpu_nvfp4.yaml
```

### DirectActor preview

Both profiles default to TemporalRepeat for action-only Actors. Both the
[single-GPU preview](configs/single_gpu_actor_oh_my_gah_nvfp4.yaml) and the
[two-GPU preview](configs/pair_2gpu_oh_my_gah_nvfp4.yaml) now use DirectActor by default
(pass `--actor-runner sglang` on the pair to use SGLang Actor instead).
Run one command at a time after setup, or append `--dry-run` to inspect the plan.

```bash
ora-ora serve --profile oh-my-gah --config configs/single_gpu_actor_oh_my_gah_nvfp4.yaml
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml
```

Add `--no-fast-w8a8-prefill` for W8A16 prefill. Other preview kernels remain enabled.
For real robots, start with lossless `--profile ordinary` and validate preview settings in simulation.

### Shared weights and robot fleets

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
For SGLang pairs, use `--transport auto` to select the `pinned_shm` ring or `--transport ogdn1_file`
to exchange snapshots through files in a shared directory. Live DirectActor pairs and fleets require `pinned_shm`.
FP8 and NVFP4 use the same state layout, so the [mixed configuration](configs/pair_2gpu_mixed_nvfp4_fp8.yaml)
can run the Actor in NVFP4 and the Thinker in FP8.

### Single-GPU deployments

- **Actor only.** Use the [standard NVFP4 configuration](configs/single_gpu_actor_nvfp4.yaml) for SGLang or the [DirectActor preview](configs/single_gpu_actor_oh_my_gah_nvfp4.yaml) for a single action session. See the component ablations and DirectActor latency below.
- **Unified serving.** The optimized FP8 baseline reached 4.19 Hz versus 3.87 Hz. The [experimental unified NVFP4 run](configs/single_gpu_full_nvfp4.yaml) stopped with a WebSocket error.
- The experimental [two-process `1+1` pair](configs/pair_1gpu_colocated_nvfp4.yaml)
  ran out of memory on a 32 GB RTX 5090. Use the [shared worker](configs/single_gpu_shared_1plus1_nvfp4.yaml)
  to keep one copy of the weights on that card.

## RTX 5090 benchmarks

These measurements used RTX 5090 GPUs (`sm_120a`, CUDA 13.0). See [docs/RESULTS.md](docs/RESULTS.md)
for workload definitions, component ablations and verification counts.

### Serving latency

| Deployment | Action P50 / P95 | Max gap | Mid-episode think stall | Live GDN | Rate |
|---|---:|---:|---:|---:|---:|
| 1-GPU unified FP8 baseline | 206.4 / 215.6 ms | 1,095.7 ms | 3,787.8 ms | — | 3.87 Hz |
| 2-GPU SGLang `1+1` (NVFP4 / FP8) | 116.9 / 118.4 ms | ~119 ms | 0.0 ms | 1.66 ms | 7.90 Hz |
| 1-GPU shared-weight `1+1` (NVFP4) | 77.8 / 110.6 ms | 137.8 ms | Interleaved | 0.042 ms (D2D) | 10.58 Hz |
| Standalone DirectActor (NVFP4, W8A16) | **70.63 / 72.97 ms** | — | — | — | **14.16 Hz** |
| Standalone DirectActor (NVFP4, W8A8) | **56.77 / 58.88 ms** | — | — | — | **17.61 Hz** |

The first three rates include planning. GPU count and planning frequency vary across runs.
Standalone DirectActor rates cover actions alone with strict BF16 ViT (`M=5` fully-accepted median:
**48.74 ms** W8A8, **61.69 ms** W8A16; mean **54.31 ms** W8A8, **68.47 ms** W8A16). Both DirectActor
runs were 100% self-deterministic across repeated cycles (`repeat=True`), ran 100% of warm turns on
the persistent CUDA Graph (including standalone sessions without opening prefill), and verified
**80/80** 51.51 MB pinned GDN snapshots. W8A8 and W8A16 can produce different outputs.

The shared worker peaked at **13.87 GiB** and passed **140/140** SHA-256 checks.
In the live `1+2` fleet, two robots shared one Actor GPU and one Thinker.
They reached **7.13 Hz aggregate** with 0.0 ms mid-episode think stall per robot.
All **14/14** snapshots (721.16 MB) matched with no cross-robot contamination.

### Component and kernel measurements

![SGLang Actor P95 without speculation and 32-token Thinker P50](docs/assets/sm120_profile_and_kernels.svg)

| Component | Baseline | Optimized | Speedup |
|---|---:|---:|---:|
| FP8 file transfer in closed-loop simulation | 302.1 ms | — | — |
| 2-GPU GDN transfer P50, 51.51 MB (file → pinned ring) | 234.1–234.8 ms | 1.66–1.71 ms | **137×–141×** |
| 1-GPU GDN copy between resident slots | — | 0.042 ms | — |
| Standalone DirectActor P50 (NVFP4, TemporalRepeat) | — | **70.63 ms** (W8A16) / **56.77 ms** (W8A8) | — |
| FP8 Actor P95 (1-GPU SGLang ablation, TemporalRepeat disabled) | 209.66 ms (4.72 Hz) | 131.07 ms (7.23 Hz) | 1.60× |
| NVFP4 Actor P95 (1-GPU SGLang ablation, TemporalRepeat disabled) | 141.24 ms | 119.45 ms | 1.18× |
| FP8 / NVFP4 Thinker P50 (32 tokens, DFlash2) | 198.9 / 153.2 ms | 181.7 / 125.6 ms | 1.09× / 1.22× |
| Hybrid FP8 ViT (86/86 frames) | 18.81 ms | 12.75 ms | 1.48× |

Fused normalization and NVFP4 quantization saved 1.71 ms per turn with 117/117 bit-exact checks.
At `M=917`, dual-pass FP8 took 12.67 ms and three-term NVFP4 took 11.57 ms.
The dual-pass FP8 speedup of 2.20×–4.62× applies to `M=16..128`.
See the [kernel verification results](docs/RESULTS.md#packaged-sm120-kernels).

### Closed-loop simulation

Each system ran six `abc-sim` tasks with five matched seeds per task and a 60 s limit.
The tasks were `spell_abc`, `spell_cat`, `spell_bair`, `count_three_into_opaque_box`,
`reasoning_pnp_equation_completion` and `reasoning_pnp_maximize_number`.
Medians include successful episodes only. Empty-plan rates count executed Thinker calls.

![Task completions by 60 and 30 seconds for five systems](docs/assets/gdn_ablation_150ep.svg)

| System | By 60 s | By 30 s | Median time to success | Empty plans | Live GDN imports |
|---|---:|---:|---:|---:|---:|
| FP8 baseline, text only | 9/30 (30.0%) | 4/30 (13.3%) | 40.74 s | 26.85% | — |
| FP8 baseline, file transfer | 23/30 (76.7%) | 9/30 (30.0%) | 32.47 s | 0.54% | — |
| FP8, shared memory | 23/30 (76.7%) | 14/30 (46.7%) | 29.57 s | 0.00% | 164/164 |
| NVFP4, `ordinary` | 23/30 (76.7%) | **15/30 (50.0%)** | **27.56 s** | 0.51% | 167/169 (98.8%) |
| NVFP4, `oh-my-gah` | **25/30 (83.3%)** | 13/30 (43.3%) | 29.75 s | 0.00% (0/186) | 156/156 (100%) |

## Call for Contributions

See [CONTRIBUTING.md](CONTRIBUTING.md) for testing and submission guidelines.

- **Kernel profiles.** Add verified static dispatch tables (`dispatch_<arch>.json`) for Hopper (`sm_90`), Ada (`sm_89`) and Blackwell Datacenter (`sm_100` / B200).
- **Fleet scaling and embodiment adapters.** Extend `MultiActorHub` with larger fleets, batched Thinker scheduling and real-robot connectors.
- **Heterogeneous runtimes.** Benchmark additional single-process Actors with batched SGLang Thinkers over the GDN state ring.
- **Learned action drafters.** Contribute distillation recipes and out-of-distribution acceptance benchmarks for community robot datasets.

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
