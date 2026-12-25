# Installation

The CLI and CPU tests run on Linux or macOS with Python 3.12 or newer.
The tested serving setups use Linux x86_64, Python 3.12, CUDA 13.0 and one or two RTX 5090 GPUs.

## Inspect a deployment on CPU

From the Ora-Ora checkout, run these commands in an activated Python environment.

```bash
python3 -m pip install -e ".[serve]"
ora-ora doctor
ora-ora serve --profile ordinary --config configs/pair_2gpu_nvfp4.yaml --dry-run
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_nvfp4.yaml --dry-run
```

The dry run prints a JSON launch plan without loading weights. Compare the role commands,
GPU assignments and WebSocket URLs before starting the servers.

## Prepare upstream Ora for GPU serving

Clone [Amazon FAR Ora](https://github.com/amazon-far/Ora) alongside this checkout.
Use the tested revision so the overlay can locate the code it patches.

```bash
export ORA_REPO_DIR="$PWD/../Ora"
git clone https://github.com/amazon-far/Ora.git "$ORA_REPO_DIR"
git -C "$ORA_REPO_DIR" checkout 851ec44c128d8507c576c1036290cf78af5b2fad
```

Follow Ora's SGLang setup in `envs/sglang` for PyTorch, SGLang and FlashInfer.
Use that environment for Ora-Ora too. If you changed environments, repeat the editable
install from the Ora-Ora checkout. Keep both repositories separate.

```bash
ora-ora install-overlay --ora-root "$ORA_REPO_DIR"
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --check
```

The installer saves the original files with a `.bak_pre_ora_ora` suffix.
Keep these backups until you uninstall the overlay.

## Download checkpoints and launch

```bash
export ORA_MODEL_DIR="$PWD/models"
./scripts/download_models.sh --precision nvfp4
ora-ora doctor --config configs/pair_2gpu_nvfp4.yaml
ora-ora serve --config configs/pair_2gpu_nvfp4.yaml --profile ordinary
```

Use `--dry-run` on the downloader to preview the commands. For a different pair,
match the download option to the [configuration](../configs/).

| Actor / Thinker | `--precision` | Configuration |
|---|---|---|
| NVFP4 / NVFP4 | `nvfp4` | [NVFP4 pair](../configs/pair_2gpu_nvfp4.yaml) |
| FP8 / FP8 | `fp8` | [FP8 pair](../configs/pair_2gpu_fp8.yaml) |
| NVFP4 / FP8 | `mixed_nvfp4_fp8` | [Mixed pair](../configs/pair_2gpu_mixed_nvfp4_fp8.yaml) |

`doctor --config` checks Python, runtime files, role flags and checkpoint paths.
Review `serving_runtime.warnings` and use `install-overlay --check` to verify the overlay.
Path checks cannot authenticate weights or confirm available GPU memory.

## Choose a profile and drafter

`ordinary` defaults to lossless W8A16 prefill. For experimental SM120 kernels and W8A8
prefill, pass `--profile oh-my-gah` to both `doctor` and `serve`. W8A8 can change outputs.
`--fast-w8a8-prefill` opts into W8A8 for one ordinary launch.

Both profiles enable target-verified `TemporalRepeat` for action-only Actors. It needs
no separate learned action drafter. SGLang uses the matching official DFlash2 checkpoint
for verification. The mixed download includes NVFP4 DFlash2 for the Actor and FP8
DFlash2 for the Thinker.

To disable Actor speculation, pass `--no-temporal-repeat` to `serve` or set
`actor.mtp_drafter.enabled` to `false` in YAML. The Thinker keeps DFlash2 for text.
To use a learned Actor drafter, select SGLang and pass `--profile oh-my-gah` with
`--mtp-drafter PATH` pointing to a separate checkpoint.

## DirectActor preview

The [single-GPU preview](../configs/single_gpu_actor_oh_my_gah_nvfp4.yaml) selects DirectActor.
For the [two-GPU preview](../configs/pair_2gpu_oh_my_gah_nvfp4.yaml), override the SGLang Actor
with `--actor-runner direct_actor`. On either topology, DirectActor requires
`--profile oh-my-gah`, NVFP4 and one action-only client. Add `--no-fast-w8a8-prefill` for W8A16 prefill.
Other preview kernels stay enabled.

```bash
ora-ora serve --profile oh-my-gah --config configs/single_gpu_actor_oh_my_gah_nvfp4.yaml --dry-run
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml --actor-runner direct_actor --dry-run
```

## State transfer and deployment options

Live DirectActor pairs and fleets require `pinned_shm`. SGLang pairs support
`pinned_shm`, `auto` (selects the same ring) and `ogdn1_file`. For file transfer,
set `ORA_GDN_V2_SHM_DIR` to a writable directory visible to both processes
and pass `--transport ogdn1_file` to `serve`.

Use `--wait-ready` to wait for the Actor port before starting the Thinker.
The experimental [co-located pair](../configs/pair_1gpu_colocated_nvfp4.yaml) always waits.
This two-process configuration ran out of memory on a 32 GB RTX 5090.
Use the shared-weight worker on that card when you need both roles.

- **One GPU, shared weights.** Inspect the [shared plan](../configs/single_gpu_shared_1plus1_nvfp4.yaml)
  with `--profile oh-my-gah --dry-run`. The CLI only prints the plan. Apply its `env` before
  starting Python. In your control loop, load `DualRoleConfig.from_yaml(path)` and pass it to
  [`SingleGpuDualRole`](../ora_ora/serving/single_gpu_dual_role.py). This worker requires W8A8.
- **One GPU, single role or unified serving.** The [Actor-only](../configs/single_gpu_actor_nvfp4.yaml)
  and [unified](../configs/single_gpu_full_nvfp4.yaml) configurations disable the GDN bridge.
  Unified planning and action generation use standard DFlash2 with TemporalRepeat disabled.
- **Two GPUs, two robots.** The [fleet plan](../configs/fleet_1plus2_nvfp4.yaml) starts an
  SGLang Actor and a serialized Thinker. Check the GPU IDs before launching.
  Drive [`MultiActorHub`](../ora_ora/coordinator/multi_actor_hub.py) from the client with
  a separate session, observations and transfer receipts for each robot.

## Restore upstream Ora

Stop both servers, then run the following command with the same upstream checkout.

```bash
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --uninstall
```
