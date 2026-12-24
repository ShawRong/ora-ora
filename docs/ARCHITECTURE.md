# Thinker–Actor serving

In a [two-GPU pair](../configs/pair_2gpu_nvfp4.yaml), Ora-Ora launches two upstream Ora processes on one host. The **Actor** on GPU 0 turns
observations into action chunks. The **Thinker** on GPU 1 generates plans while the
Actor continues using the last accepted plan.

![Actor and Thinker connected by the GDN state ring](assets/architecture_1plus1.svg)

## How a plan reaches the Actor

1. At the start of an episode, the coordinator waits for an opening plan and sends it to the Actor with the observation.
2. When the Actor requests a new plan, it exports its current Gated DeltaNet (GDN) state. The Thinker imports the matching snapshot before replanning.
3. `BoundedWaitCoordinator` limits the wait for a new plan. A zero budget lets the Actor continue immediately.
4. `StalenessPhaseGate` checks late plans against elapsed action chunks and joint movement. It can reject a stale plan or defer delivery during rapid motion.

The launcher exposes separate WebSocket endpoints. A client or controller must coordinate
both roles and request state transfers. The [coordinator](../ora_ora/coordinator/) provides that scheduling logic.

## What crosses the connection

The Actor owns the live recurrent state. Its 24 GDN layers produce a fixed 51.51 MB
snapshot of BF16 convolution and FP32 temporal state, independent of context length.
FP8 and NVFP4 share this layout, so a [mixed pair](../configs/pair_2gpu_mixed_nvfp4_fp8.yaml)
can exchange snapshots. The [simulation results](RESULTS.md) cover same-precision pairs.

[`StateConnector`](../ora_ora/connectors/base.py) defines export, import and sequence checks.
`auto` selects `pinned_shm`, a shared-memory ring. The GPU overlay pins host memory and
pipelines transfers without requiring GPU peer access. For hosts without a shared-memory ring, select
[`ogdn1_file`](../ora_ora/connectors/ogdn1_file.py). The writer publishes each snapshot
by atomic file replacement. Both processes need access to the same directory.

See [Installation](INSTALLATION.md) for the upstream overlay and launch commands.
