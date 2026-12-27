"""Single-session adapter for Ora's streaming WebSocket protocol."""

from __future__ import annotations

import argparse
import asyncio
import os
from typing import Any

from ora_ora.serving.mtp_action_drafter import is_temporal_repeat
from ora_ora.serving.overlay_hooks import wrap_streaming_server_cls


class DirectBackend:
    supports_chat_attachments = False
    supports_assistant_prefill = True
    supports_decode_options_override = True
    action_temperature_max = 0.0

    def __init__(self, runner: Any):
        self.runner = runner
        self.context = None

    async def open_session(self, context):
        import serve

        self.runner.reset_episode()
        self.context = context
        self.prompt = serve.canonical_groundings(context.prompt) if context.prompt else context.prompt
        return self

    async def reset(self):
        self.runner.reset_episode()

    async def close(self):
        self.context = None
        self.runner.reset_episode()

    def export_direct_gdn(self, msg, active_sid):
        sid = str(msg.get("sid") or active_sid)
        seq = int(msg["seq"])
        reply = {"type": "gdn_exported", "sid": sid, "seq": seq, "source_seq": seq}
        if self.context is None or active_sid != self.context.session_id or msg["type"] != "export_gdn":
            return dict(reply, ok=False, error="Expected an active action episode")
        if msg.get("gdn_mode") == "off":
            return dict(reply, ok=True, gdn_mode="off", export_ms=0.0)
        if msg.get("gdn_mode", "correct") != "correct":
            return dict(reply, ok=False, error="Only live GDN transfer is supported")
        return {**reply, **self.runner.export_gdn_pinned_shm(str(msg.get("episode_id", "")), sid, seq)}

    async def prefill_assistant(self, prefill):
        result = self.runner.prefill_opening(
            prefill.observation, None, self.prompt if not self.runner.turn else None, prefill.reasoning
        )
        return tuple(result["token_ids"])

    async def infer(self, observation):
        from ora.inference.streaming.backend import BackendActionResult, BackendDebugEvent, BackendRouteEvent, Route

        temperature = observation.action_temperature
        eff_temp = observation.temperature if temperature is None else temperature
        if eff_temp not in (None, 0) and os.environ.get("ORA_DIRECT_FORCE_GREEDY", "0") != "1":
            raise ValueError("DirectActor supports greedy action decoding only")
        want_debug = bool(self.context.debug_fields)
        exact_route = want_debug and os.environ.get("ORA_DIRECT_EXACT_ROUTE_STATS", "0") == "1"
        stats = {} if exact_route else None
        result = self.runner.step_action_jpegs(
            observation, None, prompt=self.prompt if not self.runner.turn else None, route_stats=stats
        )
        yield BackendRouteEvent(route=Route.ACTION, token_id=result.token_ids[0])
        yield BackendActionResult(token_ids=tuple(result.token_ids), actions=result.actions,
                                  timing={"total_ms": result.total_ms})
        if want_debug:
            diag = self.runner.diagnostics() if hasattr(self.runner, "diagnostics") else {}
            if os.environ.get("ORA_DIRECT_LOG_DIAG") == "1" and self.runner.turn in (2, 10):
                import sys
                print(f"[direct_actor_diag] turn={self.runner.turn} {diag}", file=sys.stderr, flush=True)
            last_route = getattr(self.runner, "_last_route_stats", None)
            fields = {
                **(last_route if isinstance(last_route, dict) else {}),
                **(stats or {}),
                "server.turn_ms": result.total_ms,
                "server.resident_tokens": self.runner.resident_tokens,
                "server.verified_steps": result.verified_steps,
                **{f"server.{k}": v for k, v in diag.items()},
            }
            yield BackendDebugEvent(fields=fields)
        cfg = getattr(self.runner, "config", None)
        if (getattr(cfg, "post_response_suffix", True)
                and getattr(getattr(self.runner, "suffix", None), "pending", None) is not None
                and hasattr(self.runner, "flush_suffix")):
            self.runner.flush_suffix()
            if hasattr(self.runner, "_bump_diag"):
                self.runner._bump_diag("post_response_suffix_flushes")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Serve one greedy NVFP4 action session")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18060)
    parser.add_argument("--profile", choices=["oh-my-gah"], required=True)
    parser.add_argument("--max-clients", type=int, choices=[1], default=1)
    parser.add_argument("--mem-fraction", type=float, default=0.72)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    parser.add_argument("--max-image-tokens", type=int, default=4096)
    return parser.parse_args(argv)


async def serve_actor(runner, args):
    import serve
    from ora.inference.streaming.server import StreamingInferenceServer, StreamingServerCfg

    cfg = runner.policy.model_cfg
    state = runner.policy.norm_stats.state
    shapes = tuple((*map(int, camera.split("=")[1].split("x")), 3) for camera in serve.DEFAULT_CAMERAS)
    processor = runner.policy.adapter.processor.image_processor

    def image_tokens(shape):
        return processor.get_number_of_image_patches(shape[0], shape[1], {}) // processor.merge_size**2

    server = wrap_streaming_server_cls(StreamingInferenceServer)(
        DirectBackend(runner),
        StreamingServerCfg(
            checkpoint_sha256="direct_actor", config_sha256="direct_actor", camera_keys=serve.CAMERAS,
            camera_shapes=shapes, state_dim=len(state["q01"] if "q01" in state else state["mean"]),
            action_space_id=serve.EMBODIMENT, action_horizon=cfg.emitted_action_horizon, action_dim=20,
            replan_stride=cfg.trained_replan_stride, action_start_offset_steps=cfg.trained_action_start_offset_steps,
            max_context_tokens=args.max_context_tokens, host=args.host, port=args.port,
            max_image_tokens=args.max_image_tokens or None,
        ),
        image_tokens=image_tokens,
    )
    await server.run()


def _default_temporal_repeat() -> bool:
    raw = os.environ.get("ORA_MTP_DRAFTER_CKPT")
    if raw is None or not raw.strip():
        return True
    if raw.strip().lower() in ("0", "off", "false", "none", "disabled"):
        return False
    return is_temporal_repeat(raw)


def main(runner_cls, config_cls):
    args = parse_args()
    config = config_cls(
        checkpoint=args.checkpoint, profile=args.profile, mem_fraction=args.mem_fraction,
        max_context_tokens=args.max_context_tokens, temporal_repeat=_default_temporal_repeat(),
        enable_gdn_ring=os.environ.get("ORA_GDN_TRANSPORT") == "pinned_shm",
        ring_slots=int(os.environ.get("ORA_GDN_RING_SLOTS", "4")),
        verify_checksum=os.environ.get("ORA_GDN_VERIFY_CHECKSUM") == "1",
        fast_w8a8_prefill=os.environ.get("ORA_MIXED_PREFILL_W8A8", "1") == "1",
        vit_w16a16=os.environ.get("ORA_VIT_W16A16", "1") == "1",
        verify_width=int(os.environ.get("ORA_VERIFY_WIDTH", "4")),
        post_response_suffix=os.environ.get("ORA_POST_RESPONSE_SUFFIX", "1") == "1",
    )
    with runner_cls(config) as runner:
        asyncio.run(serve_actor(runner, args))
