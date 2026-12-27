---
name: ora-ora
description: Deploy, benchmark, or accelerate amazon-far/Ora on NVIDIA RTX 5090 / Blackwell GPUs with Ora-Ora v0.4.0 disaggregated Thinker-Actor serving, O(1) GDN state ring, and 9 SM120 kernels.
---

# Ora-Ora v0.4.0

Run commands from the Ora-Ora checkout. For a CPU launch plan, install the CLI and append
`--dry-run` to any command below. For GPU serving, use Linux, Python 3.12, CUDA 13.0, and the
upstream Ora SGLang environment in [Installation](../../docs/INSTALLATION.md).

## Prepare NVFP4 Serving

Check out `amazon-far/Ora` at `851ec44c128d8507c576c1036290cf78af5b2fad` in `../Ora` and
activate its SGLang environment before installing Ora-Ora.

```bash
export ORA_REPO_DIR="$PWD/../Ora" ORA_MODEL_DIR="$PWD/models"
python3 -m pip install -e ".[serve]"
ora-ora install-overlay --ora-root "$ORA_REPO_DIR"
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --check
./scripts/download_models.sh --precision nvfp4
ora-ora doctor --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml
```

## Choose a Profile & Precision

- **Flagship default (`W8A16`, strict lossless):** Both `--profile ordinary` (SGLang) and
  `--profile oh-my-gah` (9-kernel `DirectActor`) default to **strict lossless `W8A16`** prefill,
  strict BF16 ViT (`vit_fp8: false`), zero-weight target-verified `TemporalRepeat` (`M=4` +
  post-response `LazySuffix`), `max_text_tokens=2048`, and in-graph anti-stall (`prevent_repeats=True`,
  `adaptive_action_temperature=True`, `base=0.05`).
- **Opt-in `W8A8`:** Pass `--fast-w8a8-prefill` (or set `actor.mixed_prefill_w8a8: true` in an
  `oh-my-gah` YAML) for `44.82 ms` Paced (`22.31 Hz`). Note that FP8 activation quantization can
  reduce accuracy on out-of-distribution camera layouts (`21/30` vs `26/30` under strict `W8A16`).
- Disable Actor drafting with `--no-temporal-repeat` or `actor.mtp_drafter.enabled: false`.

## Two GPUs, Flagship `1+1` Pair

GPU 0 runs the 9-kernel `DirectActor` and GPU 1 runs `Thinker + DFlash2` over `pinned_shm`.

```bash
# Same-precision NVFP4 + NVFP4 (flagship strict W8A16):
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml

# Hetero-precision NVFP4 DirectActor + FP8 Thinker (shared 51.51 MB GDN layout):
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_mixed_nvfp4_fp8.yaml --actor-runner direct_actor

# Standard SGLang 1+1 (lossless W8A16):
ora-ora serve --profile ordinary --config configs/pair_2gpu_nvfp4.yaml
```

## One GPU, Actor Only or Shared-Weight `1+1`

```bash
# Single-GPU 9-kernel DirectActor (strict W8A16):
ora-ora serve --profile oh-my-gah --config configs/single_gpu_actor_oh_my_gah_nvfp4.yaml

# Single-GPU shared-weight 1+1 plan (13.87 GiB VRAM, 42 us D2D GDN, 10.58 Hz; Python API):
ora-ora serve --profile oh-my-gah --config configs/single_gpu_shared_1plus1_nvfp4.yaml --dry-run
```

For `SingleGpuDualRole`, load `configs/single_gpu_shared_1plus1_nvfp4.yaml` with
`DualRoleConfig.from_yaml(path)` and drive `start_replan` / `tick` in your Python control loop.

## Two GPUs, `1+N` Fleet

```bash
ora-ora serve --profile ordinary --config configs/fleet_1plus2_nvfp4.yaml --dry-run
```

Launch without `--dry-run` and drive [`MultiActorHub`](../../ora_ora/coordinator/multi_actor_hub.py)
with private per-robot sessions (`7.13 Hz` aggregate, `0.0 ms` mid-episode stall, `14/14` snapshots).

## RTX 5090 Reference Measurements (`v0.4.0` vs Official `TRT-LLM NVFP4`)

| Engine / Mode (`policy-nvfp4 + dflash2-nvfp4`) | `spell_bair_s0` Paced / B2B | 30-ep `abc-sim` SR | Closed-Loop Server P50 | Mid-Ep Think Stall | Live GDN Sync |
|---|---:|---:|---:|---:|---:|
| **Official `TRT-LLM NVFP4`** (`1.3.0rc25`, 1-GPU) | `95.77 / 95.27 ms` | **`26/30 (86.7%)`** | `97.49 ms` (`10.26 Hz`) | `885.8 / 1,901.3 ms` | N/A |
| **`Ora-Ora v0.4.0` Strict `W8A16`** (9-kernel default) | **`49.71 / 54.69 ms`** (`20.1 Hz`) | **`26/30 (86.7%)`** | **`54.17 ms` (`18.46 Hz`)** | **`0.0 / 0.0 ms`** | `153/153` (`0.39 / 1.43 ms`) |
| **`Ora-Ora v0.4.0` Opt-In `W8A8`** (`--fast-w8a8-prefill`) | **`44.82 / 49.08 ms`** (`22.3 Hz`) | `21/30 (70.0%)` | **`49.77 ms` (`20.09 Hz`)** | **`0.0 / 0.0 ms`** | `155/155` (`0.39 / 1.43 ms`) |

- **9 SM120 Kernels:** `w4a4_decode_sm120`, `w4a4_prefill_sm120`, `w8a16_decode_sm120`, `w8a16_prefill_sm120`,
  `w8a8_prefill_fp16acc_sm120` (opt-in), `vit_w16a16_sm120`, `gdn_sm120`, `wave3_epilogue_norm_sm120`, `attn_sm120`.
- **Additional Transports:** `DirectShmClient` (`0.195 ms` IPC, `-12.3 ms` E2E vs WS+JPEG); zero-GIL `2+1`
  `VisionPeer` (`13.39 → 9.15 ms`, `-4.25 ms`, `0.0 ms` Thinker GIL).

## Restore Upstream Ora

After stopping servers, restore upstream files with:

```bash
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --uninstall
```
