# Installation

The CLI and CPU tests run on Linux or macOS with Python 3.12 or newer.
The tested serving setups use Linux x86_64, Python 3.12, CUDA 13.0 and one or two RTX 5090 GPUs.

## Inspect a deployment on CPU

From the Ora-Ora checkout, run these commands in an activated Python environment.

```bash
python3 -m pip install -e ".[serve]"
ora-ora doctor
ora-ora serve --profile ordinary  --config configs/pair_2gpu_nvfp4.yaml --dry-run
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_nvfp4.yaml --dry-run
```

The dry run prints a JSON launch plan without loading weights. Compare the role commands,
GPU assignments and WebSocket URLs before starting the servers.

## Prepare upstream Ora for GPU serving

Clone [Amazon FAR Ora](https://github.com/amazon-far/Ora.git) alongside this checkout.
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
ora-ora doctor --profile oh-my-gah --config configs/pair_2gpu_nvfp4.yaml
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_nvfp4.yaml
```

Use `--dry-run` on the downloader to preview the commands. Available flagship configurations in [`configs/`](../configs/):

| Deployment | Configuration |
|---|---|
| 2-GPU `1+1` (`DirectActor` under `oh-my-gah`, SGLang under `ordinary`) | [pair_2gpu_nvfp4.yaml](../configs/pair_2gpu_nvfp4.yaml) |
| 1-GPU shared-weight `1+1` (+ optional `DFlashWorkerV2`) | [single_gpu_shared_1plus1_nvfp4.yaml](../configs/single_gpu_shared_1plus1_nvfp4.yaml) |
| 1-GPU Actor-only (`DirectActor` under `oh-my-gah`, SGLang under `ordinary`) | [single_gpu_actor_nvfp4.yaml](../configs/single_gpu_actor_nvfp4.yaml) |
| 2-GPU `1+2` multi-robot fleet (`MultiActorHub`) | [fleet_1plus2_nvfp4.yaml](../configs/fleet_1plus2_nvfp4.yaml) |

`doctor --config` checks Python, runtime files, role flags and checkpoint paths.
Review `serving_runtime.warnings` and use `install-overlay --check` to verify the overlay.
Path checks cannot authenticate weights or confirm available GPU memory.

## Choose a profile and drafter

Both `ordinary` (SGLang) and `oh-my-gah` (`DirectActor` by default, or `--actor-runner sglang`)
enforce **strict lossless `W8A16` prefill** alongside `64` W4A4 MLPs, strict BF16 ViT, and BF16 `lm_head`.

Both profiles enable target-verified `TemporalRepeat` for action-only Actors. It needs
no separate learned action drafter. SGLang uses the matching official DFlash2 checkpoint
for verification.

To disable Actor speculation, pass `--no-temporal-repeat` to `serve` or set
`actor.mtp_drafter.enabled` to `false` in YAML. The Thinker keeps DFlash2 for text.
To use a learned Actor drafter, select SGLang (`--actor-runner sglang`) and pass `--profile oh-my-gah`
with `--mtp-drafter PATH` pointing to a separate checkpoint.

## Optional Thinker kernels on SM120 (Thinker SM120 v2)

Set `sm120_kernels: true` under `thinker` in the deployment YAML or use the environment
variable below. The launcher enables these hooks only in the Thinker process
(including `SingleGpuDualRole` when `dflash_checkpoint` is configured).

```bash
ORA_THINKER_SM120_KERNELS=1 ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_nvfp4.yaml --dry-run
```

| Thinker operation | Packaged path (`v0.5.0`) | Existing path |
|---|---|---|
| Row-wise FP8 projections | `W8A16` decode for `1–8` rows (and split decode for `9–16` rows with `N<=256`); `W8A16` prefill for `M>=512` and `N>=8192` | Intermediate shapes or bias |
| NVFP4 MLP & DFlash2 drafter `PackedLinear` | Bit-exact `W4A4` decode (`M=1..16`, including `M=9..16` dual-MMA weight-reuse for DFlash2 verify), `W4A4` prefill (`M>=64`) | `17–63` rows or incompatible packed layouts |
| Vision | `bf16_v1` for the unsharded 27-block encoder | Unsupported grids or an outer CUDA graph capture |

Unsupported inputs and cold graph captures use the original SGLang call.
In the model worker, `ora_ora.serving.thinker_sm120.get_thinker_sm120_stats()`
reports per-kernel hits, fallbacks and errors. It counts Python calls during
warmup and capture. CUDA graph replays bypass Python.

## DirectActor serving

Under `--profile oh-my-gah`, both [configs/pair_2gpu_nvfp4.yaml](../configs/pair_2gpu_nvfp4.yaml) and
[configs/single_gpu_actor_nvfp4.yaml](../configs/single_gpu_actor_nvfp4.yaml) automatically select
`DirectActor` with strict lossless `W8A16` prefill (pass `--actor-runner sglang` to use SGLang instead).
`DirectActor` requires `--profile oh-my-gah`, NVFP4 and one action-only client.

```bash
ora-ora serve --profile oh-my-gah --config configs/single_gpu_actor_nvfp4.yaml --dry-run
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_nvfp4.yaml --dry-run
```

### DirectActor opt-in extensions (`VisionPeer`, `target_rooted_verify`, host timings)

These extensions are off by default. Use the two-GPU config with matching vision weights
for camera sharing. If the overlay predates this feature, reinstall it from the saved backups
with `ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --force` before starting either role.

| Environment variable | Effect |
|---|---|
| `ORA_VISION_PEER_SOCKET` | Set a unique writable Unix socket path per pair, such as `/dev/shm/ora-vision.sock`. The Thinker owns this socket and the adjacent `.shm` file. The Actor owns the `.reply` socket. |
| `ORA_VISION_PEER_DEADLINE_MS` | Set a finite positive peer budget in milliseconds. The default is 12.0, including camera staging and local launch. An unavailable, busy, late or invalid peer triggers a full local encode. |
| `ORA_TARGET_ROOTED_VERIFY=1` | Use the target's first action token followed by the previous draft's slots 1–3 for M=4. Cold starts and a repeat guard inside the draft still skip verification. M=5 is unchanged. |
| `ORA_HOST_TIMING_BREAKDOWN=1` | Report the latest fixed turn's `camera_fill_us`, `prep_us`, `graph_submit_us`, `sync_us` and `post_us` in `runner.diagnostics()`. Submission includes any peer wait. Sync includes remaining device execution. |

The first three settings also map to `vision_peer_socket`, `vision_peer_deadline_ms` and
`target_rooted_verify` on `DirectActorConfig` or under `actor` in YAML. The launcher forwards
the socket to the Thinker. With the server's mixed camera defaults the peer prepares a separate
450×600 RGB layout for each fixed-graph camera. An incompatible layout stays local.
During a replan the Actor skips dispatch until the scheduler is idle.
Check `vision_peer_offloads` and `vision_peer_fallbacks` for outcomes. The latter includes
`vision_peer_busy_skips`. Index `verify_accept_hist` by the accepted prefix length, including zero.
`rooted_verify_hits` counts verified turns whose first token changed.

### Replans and sampling

Use `ORA_PREFIX_INVARIANT_GRAPH=1` or `actor.prefix_invariant_graph: true` to reuse a
captured action graph across plan injections. This requires full SM120 attention coverage,
the same stream and image token count, and space for the observation plus seven rows.
Check that `prefix_invariant_reuses` rises while `fixed_graph_captures` stays steady
(live-verified in v0.5.0: `1` capture, `236` reuses across 36 episodes).
An incompatible graph is discarded. If the next turn cannot fit, the static context
limit still applies.

Set `--action-top-k 25`, `ORA_ACTION_TOP_K=25`, or `actor.action_top_k: 25` to limit
positive-temperature sampling after repeat suppression. The CLI takes precedence over
the environment and YAML. Zero disables truncation. Slot zero and zero-temperature
actions keep greedy selection.

For a pair, set `coordinator.max_idle_chunks` or `coordinator.guard_fire_replan_thresh`
to a positive integer in YAML. Both default to zero. Create a `BoundedWaitCoordinator`
from `deployment.coordinator_config()` for each episode. Poll pending prefills before
the next observation, then use the Actor's debug fields after each completed chunk.

```python
if coordinator.should_replan(
    curr_chunk=completed_chunks,
    want_think=fields.get("server.want_think", False),
    guard_fires=fields.get("server.episode_guard_fires"),
):
    outcome, injection = await coordinator.dispatch_mid_episode(
        session_id=session_id, trigger_chunk=completed_chunks, trigger_state=state,
        gdn_payload=gdn_payload, think_fn=think_fn,
    )
```

Either threshold can request a plan when the native signal is quiet. Dispatch and
acceptance of a late plan restart the counters. An outstanding or deferred plan
blocks another request until polling resolves it.

## State transfer and deployment options

Live DirectActor pairs and fleets require `pinned_shm`. SGLang pairs support
`pinned_shm`, `auto` (selects the same ring) and `ogdn1_file`. For file transfer,
set `ORA_GDN_V2_SHM_DIR` to a writable directory visible to both processes
and pass `--transport ogdn1_file` to `serve`.

- **One GPU, shared weights (+ optional DFlash2).** Inspect the [shared plan](../configs/single_gpu_shared_1plus1_nvfp4.yaml)
  with `--profile oh-my-gah --dry-run`. The CLI only prints the plan. Apply its `env` before
  starting Python. In your control loop, load `DualRoleConfig.from_yaml(path)` and pass it to
  [`SingleGpuDualRole`](../ora_ora/serving/single_gpu_dual_role.py). It enforces strict
  lossless `W8A16` and supports optional `dflash_checkpoint`
  (e.g. `${ORA_MODEL_DIR:-./models}/dflash2-nvfp4`) + `dflash_step_budget_ms` (`14.0` ms) to
  attach SGLang `DFlashWorkerV2` directly onto the shared worker (`418.3 tok/s` Thinker).
- **One GPU, Actor-only.** The [Actor-only configuration](../configs/single_gpu_actor_nvfp4.yaml)
  disables the GDN bridge and serves one action-only Actor (`DirectActor` under `oh-my-gah`,
  or SGLang under `ordinary`).
- **Two GPUs, two robots.** The [fleet plan](../configs/fleet_1plus2_nvfp4.yaml) starts an
  SGLang Actor and a serialized Thinker. Check the GPU IDs before launching.
  Drive [`MultiActorHub`](../ora_ora/coordinator/multi_actor_hub.py) from the client with
  a separate session, observations and transfer receipts for each robot.

## Restore upstream Ora

Stop both servers, then run the following command with the same upstream checkout.

```bash
ora-ora install-overlay --ora-root "$ORA_REPO_DIR" --uninstall
```
