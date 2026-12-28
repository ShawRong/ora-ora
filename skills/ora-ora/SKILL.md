---
name: ora-ora
description: Deploy, benchmark, or accelerate amazon-far/Ora on NVIDIA RTX 5090 / Blackwell GPUs with Ora-Ora v0.5.0 disaggregated Thinker-Actor serving, O(1) GDN state ring, Thinker SM120 v2 + W4A4 M=9..16 DFlash2, and 1-GPU Shared DFlashWorkerV2.
---

# Ora-Ora v0.5.0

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

- **Flagship default (`100%` native `policy-nvfp4 + dflash2-nvfp4`, strict `W8A16`):** Both `--profile ordinary`
  (SGLang) and `--profile oh-my-gah` (`DirectActor`) default to **strict lossless `W8A16`** prefill
  (`64` W4A4 MLPs + `88` strict W8A16 Attn/GDN + BF16 ViT + BF16 `lm_head`), zero-weight target-verified
  `TemporalRepeat` (`M=4` + post-response `LazySuffix`), `max_text_tokens=2048`, and in-graph anti-stall
  (`prevent_repeats=True`, `adaptive_action_temperature=True`, `base=0.05`).
- **v0.5.0 Full-Blood Opt-Ins:** Add `ORA_THINKER_SM120_KERNELS=1` (Thinker SM120 v2 + `W4A4 M=9..16` DFlash2),
  `ORA_PREFIX_INVARIANT_GRAPH=1` (reuse 1 captured Actor graph across replans), and
  `ORA_VISION_PEER_SOCKET=/dev/shm/ora-vision.sock` (`VisionPeer` GPU-to-GPU ViT offload).
- **Opt-in `W8A8`:** Pass `--fast-w8a8-prefill` (or set `actor.mixed_prefill_w8a8: true`) for `44.82 ms`
  Paced (`22.31 Hz`), noting `W8A8` reduces OOD puzzle accuracy (`21/30` vs `26/30` under strict `W8A16`).
- Disable Actor drafting with `--no-temporal-repeat` or `actor.mtp_drafter.enabled: false`.

## Two GPUs, Flagship `1+1` Pair

GPU 0 runs `DirectActor` and GPU 1 runs `Thinker + DFlash2` over `pinned_shm`.

```bash
# Same-precision NVFP4 + NVFP4 (flagship strict W8A16):
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml

# Full-blood v0.5.0 (Thinker SM120 v2 + Prefix-Invariant Graph + VisionPeer):
ORA_THINKER_SM120_KERNELS=1 ORA_PREFIX_INVARIANT_GRAPH=1 \
  ORA_VISION_PEER_SOCKET=/dev/shm/ora-vision.sock \
  ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml

# Hetero-precision NVFP4 DirectActor + FP8 Thinker (shared 51.51 MB GDN layout):
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_mixed_nvfp4_fp8.yaml --actor-runner direct_actor

# Standard SGLang 1+1 (lossless W8A16):
ora-ora serve --profile ordinary --config configs/pair_2gpu_nvfp4.yaml
```

## One GPU, Actor Only or Shared-Weight `1+1` (+ DFlash2)

```bash
# Single-GPU DirectActor (strict W8A16):
ora-ora serve --profile oh-my-gah --config configs/single_gpu_actor_oh_my_gah_nvfp4.yaml

# Single-GPU shared-weight 1+1 plan (14.20 / 16.11 GiB VRAM, 42 us D2D GDN, optional DFlash2 418.3 tok/s):
ora-ora serve --profile oh-my-gah --config configs/single_gpu_shared_1plus1_nvfp4.yaml --dry-run
```

For `SingleGpuDualRole`, load `configs/single_gpu_shared_1plus1_nvfp4.yaml` with
`DualRoleConfig.from_yaml(path)` (set `dflash_checkpoint` to `${ORA_MODEL_DIR:-./models}/dflash2-nvfp4`
to attach native `DFlashWorkerV2`) and drive `run_opening_think` / `start_replan` / `tick` in Python.

## Two GPUs, `1+N` Fleet

```bash
ora-ora serve --profile ordinary --config configs/fleet_1plus2_nvfp4.yaml --dry-run
```

Launch without `--dry-run` and drive [`MultiActorHub`](../../ora_ora/coordinator/multi_actor_hub.py)
with private per-robot sessions (`7.13 Hz` aggregate in `1+2`, `0.0 ms` mid-episode stall, `14/14` snapshots).

## RTX 5090 Reference Measurements (`v0.5.0` & `v0.4.0` vs Official `TRT-LLM NVFP4`)

- **2-GPU Full-Blood `v0.5.0` (`2.0×` / `1.5×`, `n=12` per regime):**
  - `2.0×` (`60 Hz` target): **`12/12 (100.0%: 8/8 canon + 4/4 puzzles)`** vs TRT-LLM `11/12 (91.7%)`;
    `42.49 Hz` (`1.30×`), Actor P50/P95 **`49.64 / 55.04 ms` (`2.08×`)**, `0.0 ms` stall, **`17.4%`** underflows vs `98.7%`.
  - `1.5×` (`45 Hz` target): **`12/12 (100.0%: 8/8 canon + 4/4 puzzles)`** vs TRT-LLM `10/12 (83.3%)`;
    `34.74 Hz`, Actor P50/P95 **`49.82 / 54.14 ms` (`2.07×`)**, `0.0 ms` stall, **`10.2%`** underflows vs `98.4%`.
- **Thinker SM120 v2 + `W4A4 M=9..16` DFlash2:** `2.47×` on verify shapes (`max_abs=0.0`); 16-turn Thinker A/B
  `811.65 → 694.78 ms (-14.4%)`, `275.29 → 319.98 tok/s (+16.2%)`, `t=0` `-432.3 ms (-18.2%)`.
- **1-GPU `SingleGpuDualRole` + Attached `DFlashWorkerV2` (1× RTX 5090):** `418.3 tok/s` (`4.18×`), `16.11 GiB` runtime /
  `20.02 GiB` w/ MuJoCo EGL; `1.0×` `9/12 (8/8 canon, TTS 26.79 s)`; `1.5×` **`9/12` vs `7/12`** (`2/4` vs `0/4` puzzles,
  `44.90 Hz` canon, `16.83%` underflows, `-17.9%` wall sum).
- **1.0× Baseline (`v0.4.0` 30-ep `abc-sim` & `spell_bair_s0`):** Strict `W8A16` `49.71 / 54.69 ms`, **`26/30 (86.7%)`**,
  `54.17 ms` Server P50 (`18.46 Hz`, `1.80×`), `0.0 ms` stall, `153/153` GDN (`0.39 / 1.43 ms`).

## Restore Upstream Ora

After stopping servers, restore upstream files with:

```bash
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --uninstall
```
