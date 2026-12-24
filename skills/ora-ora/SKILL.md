---
name: ora-ora
description: Deploy, benchmark, or accelerate amazon-far/Ora on NVIDIA RTX 5090 / Blackwell GPUs with Ora-Ora disaggregated Thinker-Actor serving, O(1) GDN state ring, and SM120 kernels.
---

# Ora-Ora

Run commands from the Ora-Ora checkout. For a CPU plan, install the CLI and append
`--dry-run` to a launch below. For GPU serving, use Linux, Python 3.12, CUDA 13.0
and the upstream Ora SGLang environment in [Installation](../../docs/INSTALLATION.md).

## Prepare NVFP4 serving

Check out `amazon-far/Ora` at `851ec44c128d8507c576c1036290cf78af5b2fad` in `../Ora`.
Activate its SGLang environment before installing Ora-Ora.

```bash
export ORA_REPO_DIR="$PWD/../Ora" ORA_MODEL_DIR="$PWD/models"
python3 -m pip install -e ".[serve]"
ora-ora install-overlay --ora-root "$ORA_REPO_DIR"
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --check
./scripts/download_models.sh --precision nvfp4
ora-ora doctor --profile ordinary --config configs/pair_2gpu_nvfp4.yaml
```

## Choose a profile

- Start real robots with `--profile ordinary`, official weights, lossless W8A16 prefill and Actor speculation off.
- Test `--profile oh-my-gah` in simulation first. W8A8 prefill and preview kernels can change outputs.
  Add `--no-fast-w8a8-prefill` to select W8A16 while retaining preview kernels.
  Both preview YAMLs enable zero-weight TemporalRepeat.

Inspect the dry-run JSON for GPU assignments, checkpoints and endpoints. Use the same
profile and config with `doctor` before serving. Launch one configuration at a time.

## One GPU, Actor only

Use the first command for ordinary serving or the second for a single DirectActor session.
Supply plans externally if needed.

```bash
ora-ora serve --profile ordinary --config configs/single_gpu_actor_nvfp4.yaml
ora-ora serve --profile oh-my-gah --config configs/single_gpu_actor_oh_my_gah_nvfp4.yaml
```

## Two GPUs, one Actor and one Thinker

The pair uses GPU 0 for actions and GPU 1 for planning. Use a [coordinator](../../docs/ARCHITECTURE.md)
to drive both WebSockets and request GDN transfers. Keep `pinned_shm` for DirectActor.
Omit the runner override in the second command to benchmark the SGLang Actor.

```bash
ora-ora serve --profile ordinary --config configs/pair_2gpu_nvfp4.yaml
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml --actor-runner direct_actor
```

## Verify and restore

Replay the same observations after warmup. Compare action P50/P95, maximum gap,
planning stalls and GDN matches against the corresponding [results](../../docs/RESULTS.md).
Report closed-loop success separately. Check actions and snapshots before switching profiles on hardware.

After stopping both roles, restore upstream files with
`ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --uninstall`.
