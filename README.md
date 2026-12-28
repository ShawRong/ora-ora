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

**Ora-Ora** serves Amazon FAR’s native `policy-nvfp4 + dflash2-nvfp4` reasoning-and-action models on NVIDIA RTX 5090 (`sm_120a`).
The Actor streams motor actions while the Thinker replans asynchronously, exchanging a fixed **51.51 MB** Gated DeltaNet (GDN) state snapshot over pinned shared memory in `O(1)` time.

- **2-GPU Async `1+1` (`DirectActor` + Thinker SM120 v2 + `VisionPeer`):** **`49.6 ms`** Actor P50 (**`2.08×`** vs TRT-LLM), **`0.0 ms`** mid-episode stall, **`12/12 (100%)`** closed-loop SR at **`1.5×`** & **`2.0×`** realtime, **`5.7–9.7×`** fewer underflows, **`92.4%`** `VisionPeer` ViT offload, and **`1`** fixed graph capture / **`236`** prefix-invariant reuses.
- **1-GPU Shared `1+1` + Attached `DFlashWorkerV2` (`SingleGpuDualRole`):** **`20.02 GiB`** total VRAM incl. MuJoCo EGL (`16.11 GiB` runtime), **`418.3 tok/s`** Thinker (**`4.18×`**), and **`9/12`** closed-loop SR at `1.5×` (**`44.9 Hz`** canonical).
- **Lossless SM120 Kernel Stack:** **100% native NVFP4 precision** (64 W4A4 MLPs + 88 strict `W8A16` Attn/GDN + BF16 ViT + BF16 `lm_head`, zero degradation), including bit-exact **`W4A4 M=9..16`** (**`2.47×`**, `max_abs=0.0`) and Thinker SM120 v2 (**`+16.2%`** tok/s, **`-18.2%`** opening latency).

![Ora-Ora v0.5.0 vs official TensorRT-LLM NVFP4 on RTX 5090](docs/assets/ora_ora_slogan.svg)

## Flagship Benchmark (`policy-nvfp4 + dflash2-nvfp4` on RTX 5090)

| Regime & Engine (`n=12` per regime, `0` errors) | **Closed-Loop SR** | **Eff. Rate** | **Actor Server P50** | **Mid-Ep Stall** | **Chunk Underflows** |
|---|---:|---:|---:|---:|---:|
| `2.0×` Official `TRT-LLM NVFP4` (`60 Hz` target) | `11/12 (91.7%)` | `32.72 Hz` | `103.3 ms` | `962–1,227 ms` | `98.7%` (`1,667/1,689`) |
| **`2.0×` `Ora-Ora v0.5.0` (2-GPU Full-Blood)** | **`12/12 (100.0%)`** | **`42.49 Hz` (`1.30×`)** | **`49.64 ms` (`2.08×`)** | **`0.0 ms`** | **`17.4%` (`5.7×` fewer)** |
| `1.5×` Official `TRT-LLM NVFP4` (`45 Hz` target) | `10/12 (83.3%)` | `31.00 Hz` | `~103 ms` | `962–1,227 ms` | `98.4%` (`1,713/1,740`) |
| **`1.5×` `Ora-Ora v0.5.0` (2-GPU Full-Blood)** | **`12/12 (100.0%)`** | **`34.74 Hz`** | **`49.82 ms` (`2.07×`)** | **`0.0 ms`** | **`10.2%` (`9.7×` fewer)** |

See [docs/RESULTS.md](docs/RESULTS.md) for full `2.0×`/`1.5×`/`1.0×` tables, Thinker SM120 v2 A/B, 1-GPU shared `1+1`, kernel verification, and the historical GDN causal ablation.

## Quickstart

Install on Python 3.12+ and inspect launch plans on CPU (`--dry-run`):

```bash
python3 -m pip install -e ".[serve]"
ora-ora doctor

# Flagship 2-GPU 1+1 (DirectActor strict W8A16 under oh-my-gah; SGLang under ordinary):
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_nvfp4.yaml --dry-run
ora-ora serve --profile ordinary  --config configs/pair_2gpu_nvfp4.yaml --dry-run

# 1-GPU shared 1+1, 1-GPU Actor-only, and 1+2 multi-robot fleet:
ora-ora serve --profile oh-my-gah --config configs/single_gpu_shared_1plus1_nvfp4.yaml --dry-run
ora-ora serve --profile oh-my-gah --config configs/single_gpu_actor_nvfp4.yaml --dry-run
ora-ora serve --profile ordinary  --config configs/fleet_1plus2_nvfp4.yaml --dry-run
```

For live RTX 5090 serving, follow [docs/INSTALLATION.md](docs/INSTALLATION.md) to install the reversible overlay on upstream Ora and download `policy-nvfp4` + `dflash2-nvfp4`:

```bash
ora-ora install-overlay --ora-root "$ORA_REPO_DIR"
ORA_THINKER_SM120_KERNELS=1 ORA_PREFIX_INVARIANT_GRAPH=1 \
  ORA_VISION_PEER_SOCKET=/dev/shm/ora-vision.sock \
  ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_nvfp4.yaml
```

## Architecture

![One Actor and one Thinker share a fixed-size GDN snapshot](docs/assets/architecture_1plus1.svg)

Actor and Thinker coordinate via [`BoundedWaitCoordinator`](ora_ora/coordinator/bounded_wait.py) (`sync_opening_think: true`, `w_wait_ms: 0.0`) and [`StalenessPhaseGate`](ora_ora/coordinator/phase_gate.py) over the 51.51 MB `pinned_shm` GDN ring. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Documentation

- [Installation and overlay setup](docs/INSTALLATION.md)
- [Architecture and GDN state transfer](docs/ARCHITECTURE.md)
- [Benchmarks and kernel verification](docs/RESULTS.md)
- [Release changelog](CHANGELOG.md) · [Agent quick reference](llms.txt) · [Skill](skills/ora-ora/SKILL.md) · [Contributing](CONTRIBUTING.md)

## License & Citation

Licensed under [Apache License 2.0](LICENSE) ([NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [CITATION.cff](CITATION.cff)).
Built on [Amazon-FAR/Ora](https://github.com/amazon-far/Ora), [SGLang](https://github.com/sgl-project/sglang), and [FlashInfer](https://github.com/flashinfer-ai/flashinfer).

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
