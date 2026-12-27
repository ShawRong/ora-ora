# Thinker–Actor Architecture

Ora-Ora decouples high-frequency motor action generation (**Actor**) from slow chain-of-thought planning
(**Thinker**) across one or two GPUs while preserving exact recurrent-state continuity.

![Actor and Thinker connected by the GDN state ring](assets/architecture_1plus1.svg)

## 1. Deployment Topologies

- **Flagship 2-GPU `1+1` ([`pair_2gpu_oh_my_gah_nvfp4.yaml`](../configs/pair_2gpu_oh_my_gah_nvfp4.yaml)):**
  GPU 0 runs the 9-kernel [`DirectActor`](../ora_ora/serving/direct_actor_runtime.py) (strict lossless `W8A16` default; opt-in `W8A8` via `--fast-w8a8-prefill`), and GPU 1 runs the SGLang `Thinker + DFlash2` service.
- **Hetero-Precision 2-GPU `1+1` ([`pair_2gpu_mixed_nvfp4_fp8.yaml`](../configs/pair_2gpu_mixed_nvfp4_fp8.yaml)):**
  NVFP4 and FP8 share the exact same 24-layer GDN snapshot byte layout (`51,511,296` bytes), so GPU 0 can run an NVFP4 SGLang or `DirectActor` (`--profile oh-my-gah --actor-runner direct_actor`) paired with an FP8 Thinker on GPU 1.
- **Standard SGLang 2-GPU `1+1` ([`pair_2gpu_nvfp4.yaml`](../configs/pair_2gpu_nvfp4.yaml)):**
  Both roles run on SGLang under `--profile ordinary` with lossless `W8A16` and target-verified `TemporalRepeat`.
- **Single-GPU Shared-Weight `1+1` ([`single_gpu_shared_1plus1_nvfp4.yaml`](../configs/single_gpu_shared_1plus1_nvfp4.yaml)):**
  [`SingleGpuDualRole`](../ora_ora/serving/single_gpu_dual_role.py) keeps one copy of NVFP4 weights on a single 32 GB GPU with separate KV/GDN slots and `42 µs` in-VRAM D2D state copies.
- **Multi-Robot `1+N` Fleet ([`fleet_1plus2_nvfp4.yaml`](../configs/fleet_1plus2_nvfp4.yaml)):**
  [`MultiActorHub`](../ora_ora/coordinator/multi_actor_hub.py) multiplexes private per-robot Actor sessions against one serialized Thinker over `pinned_shm`.

## 2. How a Plan Reaches the Actor

1. **Opening Sync-0:** At episode start, the coordinator waits once for the Thinker’s opening plan (`sync_opening_think: true`) and injects it into the Actor (`max_text_tokens: 2048`).
2. **In-Graph Route Signal:** On every action turn, `DirectActor` computes `server.p_think`, `server.want_think`, and `server.action_entropy_h0` directly inside the persistent CUDA Graph (`~5 µs`).
3. **O(1) Live GDN Export & Async Replan:** When replanning triggers, the Actor exports its live 24-layer GDN state (`51.51 MB`) into the pinned shared-memory ring (`~0.39 ms` in live `abc-sim`), and the Thinker imports the matching sequence (`~1.43 ms`) before generating the next plan.
4. **Bounded Wait & Staleness Gate:** [`BoundedWaitCoordinator`](../ora_ora/coordinator/bounded_wait.py) bounds mid-episode waiting (`w_wait_ms: 0.0` = pure async, `0.0 ms` mid-episode think stall), and [`StalenessPhaseGate`](../ora_ora/coordinator/phase_gate.py) validates late plans against elapsed chunks and joint motion before injection.

## 3. DirectActor Persistent Graph, Speculative Decoding & Anti-Stall

- **Single-Sync Persistent Action Graph:** `DirectActor` captures the entire steady-state action turn (3-camera preprocessing + strict BF16 `vit_w16a16_sm120` + 32-layer Transformer with all 9 SM120 kernels + conditional `M=4` verify/decode + FP32 FSQ decode) into one CUDA Graph with device-side conditional branching.
- **Target-Verified `TemporalRepeat` (`M=4`) + Post-Response `LazySuffix`:** Proposes the previous turn’s action tokens without extra drafter weights. On partial acceptance, GDN state rolls back to the exact accepted prefix; the final 3-token suffix commits asynchronously after publishing the action chunk, hiding `4.4–5.1 ms` behind robot control slack.
- **In-Graph Anti-Stall Guard:** Live serving enables zero-overhead CUDA-Graph-native `prevent_repeats` (masking repeated action tokens at `repeat_slot` without breaking `M=4` verification in steady state) and `adaptive_action_temperature` (`base=0.05`, `+0.1` ramp on repeat via `argmax(scores + T * gumbel)`), matching upstream `serve.py` while keeping `T=0, prevent_repeats=False` bit-exact for deterministic replay.

## 4. Transports & Optional Multi-GPU Vision Offload

- **`PinnedShm` GDN Ring ([`gdn_transport_ring.py`](../ora_ora/serving/gdn_transport_ring.py)):** 4-slot pinned host shared-memory ring (`1.78 ms` default / `63.55 ms` chunk-hashed) requiring no NVLink or GPU P2P. Fallback [`ogdn1_file`](../ora_ora/connectors/ogdn1_file.py) uses atomic file replacement for SGLang pairs.
- **Zero-Copy SHM Observations ([`direct_shm_transport.py`](../ora_ora/serving/direct_shm_transport.py)):** [`DirectShmClient`](../ora_ora/serving/direct_shm_transport.py) bypasses WebSocket+JPEG serialization (`0.195 ms` IPC, `-12.3 ms` E2E).
- **Zero-GIL `2+1` `VisionPeer` ([`vision_peer.py`](../ora_ora/serving/vision_peer.py)):** Splits 3-camera ViT encoding across Actor + Thinker GPUs over pinned SHM + `AF_UNIX` (`13.39 → 9.15 ms`, `0.0 ms` Thinker GIL).

See [Installation](INSTALLATION.md) for upstream overlay setup and [Results](RESULTS.md) for full benchmarks.
