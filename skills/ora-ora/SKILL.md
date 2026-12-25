---
name: ora-ora
description: Deploy, benchmark, or accelerate amazon-far/Ora on NVIDIA RTX 5090 / Blackwell GPUs with Ora-Ora disaggregated Thinker-Actor serving, O(1) GDN state ring, and SM120 kernels.
---

# Ora-Ora v0.3.1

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

- Start real robots with `--profile ordinary`, official weights and lossless W8A16 prefill.
- Test `--profile oh-my-gah` in simulation first. W8A8 prefill and preview kernels can change outputs.
  For DirectActor, add `--no-fast-w8a8-prefill` to select W8A16 while retaining preview kernels.
- Both profiles default to zero-weight, target-verified TemporalRepeat for action-only Actors.
  SGLang uses the matching official DFlash2 checkpoint. Disable Actor drafting with
  `--no-temporal-repeat` or set `actor.mtp_drafter.enabled` to `false` in YAML.
  Learned Actor drafters require SGLang, `--profile oh-my-gah` and `--mtp-drafter PATH`.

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
to drive both WebSockets and request GDN transfers. Keep `pinned_shm` for live DirectActor pairs and fleets.
The `oh-my-gah` pair defaults to DirectActor; pass `--actor-runner sglang` to benchmark the SGLang Actor instead.

```bash
ora-ora serve --profile ordinary --config configs/pair_2gpu_nvfp4.yaml
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_oh_my_gah_nvfp4.yaml
```

## One GPU, shared-weight `1+1`

```bash
ora-ora serve --profile oh-my-gah --config configs/single_gpu_shared_1plus1_nvfp4.yaml --dry-run
```

Use this [shared worker](../../ora_ora/serving/single_gpu_dual_role.py) when both roles must
fit on one 32 GB card. It requires the W8A8 preview. The CLI provides a plan only.
Set the plan's `env` before starting your Python process, including the overlay in `PYTHONPATH`.
Load the [YAML](../../configs/single_gpu_shared_1plus1_nvfp4.yaml) with `DualRoleConfig.from_yaml(path)`.
Use `SingleGpuDualRole(config)` as a context manager on one thread. Call `start_replan`
when idle and `tick` to publish an action before each slice of Thinker decoding.

## Two GPUs, `1+N` fleet

```bash
ora-ora serve --profile ordinary --config configs/fleet_1plus2_nvfp4.yaml --dry-run
```

Check the [fleet plan](../../configs/fleet_1plus2_nvfp4.yaml) for GPU 1 (two Actor sessions)
and GPU 6 (one serialized Thinker). Remove `--dry-run` to start the services.
Import [`MultiActorHub`](../../ora_ora/coordinator/multi_actor_hub.py) from `ora_ora.coordinator`
in the client. Create one hub per episode with the robot count, Thinker callback,
`shm_root` and `ring_slots` from the plan. Apply `max_text_tokens` in the Thinker callback.
For device exports, supply an `export` callback and return the matching import receipt
with the Thinker result. Poll each robot before dispatching its next plan.

## RTX 5090 reference measurements

| [DirectActor](../../ora_ora/serving/direct_actor_runtime.py) | P50 | P95 | Mean | `M=5` Full P50 | Rate |
|---|---:|---:|---:|---:|---:|
| Strict W8A8 (`oh-my-gah`) | 56.77 ms | 58.88 ms | 54.31 ms | 48.74 ms | 17.61 Hz |
| Lossless W8A16 | 70.63 ms | 72.97 ms | 68.47 ms | 61.69 ms | 14.16 Hz |

- Both DirectActor runs kept strict BF16 ViT (`vit_fp8: false`), were 100% self-deterministic across
  repeated cycles (`repeat=True`), ran 100% of warm turns on the persistent CUDA Graph (including
  standalone sessions without opening prefill), and verified 80/80 valid 51.51 MB pinned GDN snapshots,
  wiring `w4a4_decode_sm120`, `w4a4_prefill_sm120`, `w8a16_decode_sm120` (single + fused dual projection),
  and `w8a8_prefill_fp16acc_sm120` (under W8A8).
  Stream syncs fell from 9.5 to 1 per turn. Check each precision against its own reference.
- Shared-weight `1+1` avoided the two-process OOM and peaked at 13.87 GiB.
  The 51.51 MB D2D copy took 0.042 ms (42 µs). SHA-256 matched in 100% of checks,
  with zero contamination in 140/140 checks. The pair reached 10.58 Hz (2.73× the
  monolithic FP8 baseline of 3.87 Hz). Maximum gap fell from 1,095.7 ms to 137.80 ms (−87.4%).
- Live `1+2` used `robot_0` (`spell_bair`) and `robot_1` (`spell_cat`) with one Thinker on GPU 6.
  All 14/14 snapshots (721.16 MB) matched byte for byte with zero cross-robot contamination.
  Both robots recorded 0.0 ms mid-episode think stall. Two Actors time-sharing one Actor GPU
  delivered 7.13 Hz aggregate.

## Verify and restore

Replay the same observations after warmup. Compare action P50/P95, maximum gap,
planning stalls and GDN matches against the corresponding [results](../../docs/RESULTS.md).
Report closed-loop success separately. Check actions and snapshots before switching profiles on hardware.

After stopping both roles, restore upstream files with
`ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --uninstall`.
