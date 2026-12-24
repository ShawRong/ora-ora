# Installation

The CLI and CPU tests run on Linux or macOS with Python 3.12 or newer.
The tested serving setup uses Linux x86_64, Python 3.12, CUDA 13.0 and two RTX 5090 GPUs.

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

`ordinary` uses W8A16 prefill by default. `--fast-w8a8-prefill` opts into W8A8 for one launch.
For the experimental W8A8 profile, pass `--profile oh-my-gah` to both `doctor` and `serve`.
The two `oh_my_gah` configs enable `--mtp-drafter temporal_repeat` without a learned drafter checkpoint.
Other configs disable Actor speculation by default. Learned drafters require a separate checkpoint.

The pair configurations use `pinned_shm`. The `--transport auto` option selects the same
ring. For the file-backed fallback, set `ORA_GDN_V2_SHM_DIR` to a writable directory
visible to both processes and pass `--transport ogdn1_file` to `serve`.

Use `--wait-ready` to wait for the Actor port before starting the Thinker.
The experimental [co-located pair](../configs/pair_1gpu_colocated_nvfp4.yaml) always waits.
Memory use and graph capture for this co-located configuration remain unverified.
For a single process, choose the [Actor-only](../configs/single_gpu_actor_nvfp4.yaml)
or [unified](../configs/single_gpu_full_nvfp4.yaml) NVFP4 configuration. Both disable the GDN bridge.

## Restore upstream Ora

Stop both servers, then run the following command with the same upstream checkout.

```bash
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --uninstall
```
