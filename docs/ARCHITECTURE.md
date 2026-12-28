# Thinker–Actor Architecture

Ora-Ora decouples high-frequency motor action generation (**Actor**) from slow chain-of-thought planning
(**Thinker**) across one or two GPUs while preserving exact recurrent-state continuity and native
`policy-nvfp4 + dflash2-nvfp4` precision (`64` W4A4 MLPs + `88` strict `W8A16` Attn/GDN + BF16 ViT + BF16 `lm_head`).

![Actor and Thinker connected by the GDN state ring](assets/architecture_1plus1.svg)

## 1. Deployment Topologies

- **Flagship 2-GPU `1+1` ([`pair_2gpu_oh_my_gah_nvfp4.yaml`](../configs/pair_2gpu_oh_my_gah_nvfp4.yaml)):**
  GPU 0 runs [`DirectActor`](../ora_ora/serving/direct_actor_runtime.py) (strict lossless `W8A16` default; opt-in `W8A8` via `--fast-w8a8-prefill`), and GPU 1 runs the SGLang `Thinker + DFlash2` service (with opt-in `ORA_THINKER_SM120_KERNELS=1` and `VisionPeer` ViT offload).
- **Hetero-Precision 2-GPU `1+1` ([`pair_2gpu_mixed_nvfp4_fp8.yaml`](../configs/pair_2gpu_mixed_nvfp4_fp8.yaml)):**
  NVFP4 and FP8 share the exact same 24-layer GDN snapshot byte layout (`51,511,296` bytes), so GPU 0 can run an NVFP4 SGLang or `DirectActor` (`--profile oh-my-gah --actor-runner direct_actor`) paired with an FP8 Thinker on GPU 1.
- **Standard SGLang 2-GPU `1+1` ([`pair_2gpu_nvfp4.yaml`](../configs/pair_2gpu_nvfp4.yaml)):**
  Both roles run on SGLang under `--profile ordinary` with lossless `W8A16` and target-verified `TemporalRepeat`.
- **Single-GPU Shared-Weight `1+1` + Attached `DFlashWorkerV2` ([`single_gpu_shared_1plus1_nvfp4.yaml`](../configs/single_gpu_shared_1plus1_nvfp4.yaml)):**
  [`SingleGpuDualRole`](../ora_ora/serving/single_gpu_dual_role.py) keeps one copy of native `policy-nvfp4` weights on a single 32 GB GPU with separate Actor/Thinker KV/GDN slots, strict `W8A16` deadline-aware slack interleaving (`deadline_margin_ms`, `prefill_budget_ms`, `dflash_step_budget_ms`), `42 µs` in-VRAM D2D state copies, and optional native SGLang `DFlashWorkerV2` attached directly onto the shared `TpModelWorker` (**`418.3 tok/s`** Thinker at `11.83 ms/step`, **`16.11 GiB`** runtime / **`20.02 GiB`** combined with MuJoCo EGL).
- **Multi-Robot `1+N` Fleet ([`fleet_1plus2_nvfp4.yaml`](../configs/fleet_1plus2_nvfp4.yaml)):**
  [`MultiActorHub`](../ora_ora/coordinator/multi_actor_hub.py) multiplexes private per-robot Actor sessions against one serialized Thinker over `pinned_shm`.

## 2. How a Plan Reaches the Actor

1. **Opening Sync-0:** At episode start, the coordinator waits once for the Thinker’s opening plan (`sync_opening_think: true`) and injects it into the Actor (`max_text_tokens: 2048`).
2. **In-Graph Route Signal & Bounded Idle Recovery:** On every action turn, `DirectActor` computes `server.p_think`, `server.want_think`, and `server.action_entropy_h0` directly inside the persistent CUDA Graph (`~5 µs`). In v0.5.0, [`BoundedWaitCoordinator`](../ora_ora/coordinator/bounded_wait.py) also supports `max_idle_chunks` and `guard_fire_replan_thresh` to recover cleanly if the native signal stays quiet.
3. **O(1) Live GDN Export & Async Replan:** When replanning triggers, the Actor exports its live 24-layer GDN state (`51.51 MB`) into the pinned shared-memory ring (`~0.39 ms` in live `abc-sim`), and the Thinker imports the matching sequence (`~1.43 ms`) before generating the next plan.
4. **Bounded Wait, Staleness Gate & Adaptive Speed:** [`BoundedWaitCoordinator`](../ora_ora/coordinator/bounded_wait.py) bounds mid-episode waiting (`w_wait_ms: 0.0` = pure async, `0.0 ms` mid-episode think stall), [`StalenessPhaseGate`](../ora_ora/coordinator/phase_gate.py) validates late plans against elapsed chunks and joint motion before injection, and the opt-in [`AdaptiveSpeedController`](../ora_ora/coordinator/adaptive_speed.py) modulates chunk playback speed using action entropy, `p_think`, gripper motion deltas, and post-injection cooldowns while reporting joint jerk metrics.

## 3. DirectActor Prefix-Invariant Graph, Speculative Decoding & Anti-Stall

- **Prefix-Invariant Persistent Action Graph:** `DirectActor` captures the entire steady-state action turn (3-camera preprocessing + strict BF16 `vit_w16a16_sm120` + 32-layer Transformer with SM120 kernels + conditional `M=4` verify/decode + FP32 FSQ decode) into one CUDA Graph with device-side conditional branching. With `ORA_PREFIX_INVARIANT_GRAPH=1`, the captured graph is reused directly across plan injections (`1` capture, `236` reuses across 36 live episodes, `0` CUDA errors).
- **Target-Verified `TemporalRepeat` (`M=4`, Opt-In `target_rooted_verify`) + `LazySuffix`:** Proposes the previous turn’s action tokens without extra drafter weights. On partial acceptance, GDN state rolls back to the exact accepted prefix; the final 3-token suffix commits asynchronously after publishing the action chunk, hiding `4.4–5.1 ms` behind robot control slack.
- **In-Graph Anti-Stall Guard:** Live serving enables zero-overhead CUDA-Graph-native `prevent_repeats` (masking repeated action tokens at `repeat_slot` without breaking `M=4` verification in steady state) and `adaptive_action_temperature` (`base=0.05`, `+0.1` ramp on repeat via `argmax(scores + T * gumbel)`), matching upstream `serve.py` while keeping `T=0, prevent_repeats=False` bit-exact for deterministic replay. Optional `action_top_k` truncates positive-temperature sampling after repeat suppression.

## 4. Lossless Thinker SM120 v2 & Multi-GPU Extensions

- **Thinker SM120 v2 + `W4A4 M=9..16` DFlash2 Kernel ([`thinker_sm120.py`](../ora_ora/serving/thinker_sm120.py)):** Hardware-calibrated `W8A16` crossover (`1<=m<=8` decode, `9<=m<=16 & n<=256` split decode, `m>=512 & n>=8192` prefill), strict BF16 `vit_w16a16_sm120`, and custom SM120 `W4A4 M=9..16` dual-MMA weight-reuse verification (`2.47×`, `max_abs=0.0`) wired into both target verify and DFlash2 drafter `PackedLinear` layers.
- **`PinnedShm` GDN Ring ([`gdn_transport_ring.py`](../ora_ora/serving/gdn_transport_ring.py)):** 4-slot pinned host shared-memory ring (`1.78 ms` default / `63.55 ms` chunk-hashed) requiring no NVLink or GPU P2P. Fallback [`ogdn1_file`](../ora_ora/connectors/ogdn1_file.py) uses atomic file replacement for SGLang pairs.
- **Zero-Copy SHM Observations ([`direct_shm_transport.py`](../ora_ora/serving/direct_shm_transport.py)):** [`DirectShmClient`](../ora_ora/serving/direct_shm_transport.py) bypasses WebSocket+JPEG serialization (`0.195 ms` IPC, `-12.3 ms` E2E) and preserves server-scoped SHM rings across multi-episode `DirectBackend.close()`.
- **Zero-GIL `2+1` `VisionPeer` ([`vision_peer.py`](../ora_ora/serving/vision_peer.py)):** Splits 3-camera ViT encoding across Actor + Thinker GPUs over pinned SHM + `AF_UNIX` (`5,045/5,461 = 92.4%` live offload rate in 36-episode v0.5.0 runs), paired with SGLang idle scheduler GIL yielding so background Thinker loops never starve peer dispatch.

See [Installation](INSTALLATION.md) for upstream overlay setup and [Results](RESULTS.md) for full benchmarks.
