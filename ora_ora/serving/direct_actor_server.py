"""Single-session adapter for Ora's streaming WebSocket protocol."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from typing import Any, Sequence

from ora_ora.serving.direct_shm_transport import DirectShmReceiver, ShmObservationHandle
from ora_ora.serving.mtp_action_drafter import is_temporal_repeat
from ora_ora.serving.overlay_hooks import install_fast_host_jpeg_hook, wrap_streaming_server_cls
from ora_ora.serving.vision_peer import DEFAULT_VISION_PEER_DEADLINE_MS


def _serialize_debug_field(v: Any) -> str | int | float | bool | None:
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (list, tuple)):
        return ",".join(map(str, v))
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True)
    return str(v)


def _extract_shm_handle(obj: Any) -> ShmObservationHandle | None:
    if isinstance(obj, ShmObservationHandle):
        return obj
    handle = getattr(obj, "_ora_shm_handle", None)
    return handle if isinstance(handle, ShmObservationHandle) else None


def _validate_shm_obs_envelope(msg: dict[str, Any], protocol_error_cls: type[Exception]) -> None:
    sid = msg.get("session_id")
    if not isinstance(sid, str) or not sid:
        raise protocol_error_cls("session_id must be a non-empty string")
    for field in ("observation_seq", "capture_time_ns", "shm_slot_idx"):
        val = msg.get(field)
        if type(val) is not int or val < 0:
            raise protocol_error_cls(f"{field} must be a non-negative integer")
    budget = msg.get("deadline_budget_ms")
    if type(budget) not in (int, float) or not math.isfinite(float(budget)) or float(budget) <= 0:
        raise protocol_error_cls("deadline_budget_ms must be positive and finite")
    if msg.get("shm_generation") is not None and (type(msg["shm_generation"]) is not int or msg["shm_generation"] <= 0):
        raise protocol_error_cls("shm_generation must be a positive integer")
    if msg.get("shm_name") is not None and (not isinstance(msg["shm_name"], str) or not msg["shm_name"]):
        raise protocol_error_cls("shm_name must be a non-empty string")


def install_shm_observation_hook(streaming_server_cls: Any, stream_srv_mod: Any) -> None:
    """Enable `image_encoding == "shm"` zero-copy slot acquisition while keeping JPEG fallback."""
    if getattr(streaming_server_cls, "_ora_ora_shm_obs_patched", False):
        return
    protocol_error_cls = getattr(stream_srv_mod, "ProtocolError", RuntimeError)

    # 1. Allow lightweight `image_encoding == "shm"` MsgPack observation messages through unpack_message
    orig_unpack = getattr(stream_srv_mod, "unpack_message", None)
    if callable(orig_unpack) and not getattr(orig_unpack, "_ora_ora_shm_unpack_wrapped", False):
        def _shm_aware_unpack(payload: bytes, *, max_size: int = 50 * 1024 * 1024) -> dict[str, Any]:
            import msgpack  # type: ignore[import-not-found]

            if len(payload) > max_size:
                raise protocol_error_cls(f"message exceeds max_size={max_size}")
            raw_msg = msgpack.unpackb(payload, raw=False)
            if isinstance(raw_msg, dict):
                mtype = raw_msg.get("type")
                if mtype == "observation" and raw_msg.get("image_encoding") == "shm":
                    _validate_shm_obs_envelope(raw_msg, protocol_error_cls)
                    return raw_msg
                if (
                    mtype == "assistant_prefill"
                    and isinstance(raw_msg.get("observation"), dict)
                    and raw_msg["observation"].get("image_encoding") == "shm"
                ):
                    obs_msg = raw_msg["observation"]
                    _validate_shm_obs_envelope(obs_msg, protocol_error_cls)
                    if obs_msg.get("session_id") != raw_msg.get("session_id"):
                        raise protocol_error_cls("assistant prefill observation must belong to the same session")
                    for field in ("request_id", "reasoning", "author"):
                        val = raw_msg.get(field)
                        if not isinstance(val, str) or not val.strip():
                            raise protocol_error_cls(f"{field} must be a non-empty string")
                    return raw_msg
            return orig_unpack(payload, max_size=max_size)

        _shm_aware_unpack._ora_ora_shm_unpack_wrapped = True  # type: ignore[attr-defined]
        stream_srv_mod.unpack_message = _shm_aware_unpack

    # 2. Release rejected/superseded SHM handles in EpisodeSessionActor so IN_USE slots never leak
    session_actor_cls = getattr(stream_srv_mod, "EpisodeSessionActor", None)
    if session_actor_cls is not None and not getattr(session_actor_cls, "_ora_ora_shm_submit_wrapped", False):
        orig_submit = getattr(session_actor_cls, "submit", None)
        if callable(orig_submit):
            async def _shm_safe_submit(self: Any, observation: Any, *, manual: bool = False) -> Any:
                prev_pending = getattr(self, "_pending", None)
                try:
                    status = await orig_submit(self, observation, manual=manual)
                except BaseException:
                    obs_handle = _extract_shm_handle(observation)
                    if obs_handle is not None and not obs_handle.released:
                        obs_handle.release()
                    raise
                prev_handle = _extract_shm_handle(prev_pending)
                if (
                    prev_handle is not None
                    and prev_pending is not getattr(self, "_pending", None)
                    and prev_pending is not observation
                    and not prev_handle.released
                ):
                    prev_handle.release()
                obs_handle = _extract_shm_handle(observation)
                if (
                    obs_handle is not None
                    and getattr(status, "value", status) != "accepted"
                    and not obs_handle.released
                ):
                    obs_handle.release()
                return status

            session_actor_cls.submit = _shm_safe_submit
            session_actor_cls._ora_ora_shm_submit_wrapped = True

    # 3. Acquire zero-copy SHM slots inside _observation_from_message; delegate JPEG/raw verbatim
    orig_decode = streaming_server_cls._observation_from_message

    def _shm_or_ws_obs(self: Any, message: dict[str, Any], camera_shapes: Any = None) -> Any:
        if message.get("image_encoding") == "shm":
            backend = getattr(self, "_backend", None)
            receiver = getattr(backend, "shm_receiver", None)
            effective_shapes = (
                getattr(self.config, "camera_shapes", None) if camera_shapes is None else camera_shapes
            )
            norm_shapes = (
                None
                if effective_shapes is None
                else tuple(tuple(int(d) for d in sh) for sh in effective_shapes)
            )
            shm_name = message.get("shm_name")
            if receiver is None and shm_name and hasattr(backend, "attach_shm_receiver"):
                receiver = backend.attach_shm_receiver(
                    str(shm_name),
                    expected_camera_shapes=norm_shapes,
                )
            if receiver is None:
                raise protocol_error_cls("SHM observation received without an attached SHM ring")
            if shm_name and str(shm_name).lstrip("/") != receiver.spec.shm_name:
                raise protocol_error_cls(
                    f"SHM ring name mismatch: expected {receiver.spec.shm_name!r}, got {shm_name!r}"
                )
            if norm_shapes is not None and receiver.spec.camera_shapes != norm_shapes:
                raise protocol_error_cls(
                    f"SHM camera_shapes mismatch: expected {norm_shapes!r}, got {receiver.spec.camera_shapes!r}"
                )
            try:
                slot_idx = int(message["shm_slot_idx"])
                handle = receiver.acquire_slot(
                    slot_idx,
                    expected_seq=message.get("observation_seq"),
                    expected_generation=message.get("shm_generation"),
                    expected_episode_id=message.get("episode_id"),
                    expected_camera_keys=getattr(self.config, "camera_keys", None),
                    deadline_budget_ms=float(message.get("deadline_budget_ms", 5000.0)),
                    temperature=message.get("temperature"),
                    action_temperature=message.get("action_temperature"),
                )
            except Exception as exc:
                raise protocol_error_cls(f"Invalid SHM observation: {exc}") from exc
            stream_obs_cls = getattr(stream_srv_mod, "StreamingObservation", None)
            if stream_obs_cls is not None:
                try:
                    obs = handle.as_streaming_observation(stream_obs_cls)
                    object.__setattr__(obs, "_ora_shm_handle", handle)
                    return obs
                except BaseException:
                    handle.release()
                    raise
            return handle
        return orig_decode(self, message, camera_shapes=camera_shapes)

    streaming_server_cls._observation_from_message = _shm_or_ws_obs
    streaming_server_cls._ora_ora_shm_obs_patched = True


class DirectBackend:
    supports_chat_attachments = False
    supports_assistant_prefill = True
    supports_decode_options_override = True
    action_temperature_max = 0.0

    def __init__(
        self,
        runner: Any,
        *,
        shm_receiver: DirectShmReceiver | None = None,
        expected_camera_keys: Sequence[str] | None = None,
        expected_camera_shapes: Sequence[tuple[int, int, int]] | None = None,
        expected_state_dim: int | None = None,
        verify_shm_checksum: bool = False,
    ):
        self.runner = runner
        cfg = getattr(runner, "config", None)
        allows_temp = bool(
            cfg is not None and (
                getattr(cfg, "adaptive_action_temperature", False)
                or float(getattr(cfg, "base_action_temperature", 0.0) or 0.0) > 0.0
            )
        )
        self.action_temperature_max = 1.0 if allows_temp else 0.0
        self.context = None
        self.prompt = None
        self.shm_receiver = shm_receiver
        self._owns_shm_receiver = False
        self._expected_camera_keys = None if expected_camera_keys is None else tuple(expected_camera_keys)
        self._expected_camera_shapes = (
            None if expected_camera_shapes is None else tuple(tuple(int(d) for d in sh) for sh in expected_camera_shapes)
        )
        self._expected_state_dim = None if expected_state_dim is None else int(expected_state_dim)
        self._verify_shm_checksum = bool(verify_shm_checksum)

    def attach_shm_receiver(
        self,
        shm_name: str,
        *,
        expected_camera_shapes: Sequence[tuple[int, int, int]] | None = None,
        verify_checksum: bool | None = None,
        register_cuda_host: bool = False,
    ) -> DirectShmReceiver:
        self.detach_shm_receiver()
        shapes = (
            self._expected_camera_shapes
            if expected_camera_shapes is None
            else tuple(tuple(int(d) for d in sh) for sh in expected_camera_shapes)
        )
        receiver = DirectShmReceiver.attach(
            shm_name,
            expected_camera_keys=self._expected_camera_keys,
            expected_camera_shapes=shapes,
            expected_state_dim=self._expected_state_dim,
            verify_checksum=self._verify_shm_checksum if verify_checksum is None else bool(verify_checksum),
            register_cuda_host=register_cuda_host,
        )
        self.shm_receiver = receiver
        self._owns_shm_receiver = True
        return receiver

    def detach_shm_receiver(self) -> None:
        if self.shm_receiver is not None and self._owns_shm_receiver:
            self.shm_receiver.close()
        self.shm_receiver = None
        self._owns_shm_receiver = False

    async def open_session(self, context):
        import serve

        self.runner.reset_episode()
        if self.shm_receiver is not None:
            self.shm_receiver.release_all_active()
            self.shm_receiver.reset_sequence_tracking()
        self.context = context
        self.prompt = serve.canonical_groundings(context.prompt) if context.prompt else context.prompt
        return self

    async def reset(self):
        self.runner.reset_episode()
        if self.shm_receiver is not None:
            self.shm_receiver.release_all_active()
            self.shm_receiver.reset_sequence_tracking()

    async def close(self):
        self.context = None
        if self.shm_receiver is not None:
            self.shm_receiver.release_all_active()
            self.shm_receiver.reset_sequence_tracking()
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
        obs = prefill.observation
        shm_handle = _extract_shm_handle(obs)
        try:
            max_text = getattr(getattr(self.runner, "config", None), "max_text_tokens", 2048)
            result = self.runner.prefill_opening(
                obs, None, self.prompt if not self.runner.turn else None, prefill.reasoning,
                max_text_tokens=max_text,
            )
            return tuple(result["token_ids"])
        finally:
            if shm_handle is not None and not shm_handle.released:
                shm_handle.release()

    async def infer(self, observation):
        from ora.inference.streaming.backend import BackendActionResult, BackendDebugEvent, BackendRouteEvent, Route

        shm_handle = _extract_shm_handle(observation)
        try:
            temperature = getattr(observation, "action_temperature", None)
            eff_temp = getattr(observation, "temperature", None) if temperature is None else temperature
            if (eff_temp not in (None, 0) and self.action_temperature_max <= 0.0
                    and os.environ.get("ORA_DIRECT_FORCE_GREEDY", "0") != "1"):
                raise ValueError("DirectActor supports greedy action decoding only")
            want_debug = bool(self.context is not None and self.context.debug_fields)
            exact_route = want_debug and os.environ.get("ORA_DIRECT_EXACT_ROUTE_STATS", "0") == "1"
            stats = {} if exact_route else None
            prompt = self.prompt if not self.runner.turn else None
            if shm_handle is not None:
                result = self.runner.step_action_shm(shm_handle, prompt=prompt, route_stats=stats)
            else:
                result = self.runner.step_action_jpegs(observation, None, prompt=prompt, route_stats=stats)
        except BaseException:
            if shm_handle is not None and not shm_handle.released:
                shm_handle.release()
            raise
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
                **{f"server.{k}": _serialize_debug_field(v) for k, v in diag.items()},
            }
            yield BackendDebugEvent(fields=fields)
        cfg = getattr(self.runner, "config", None)
        if (getattr(cfg, "post_response_suffix", True)
                and getattr(getattr(self.runner, "suffix", None), "pending", None) is not None
                and hasattr(self.runner, "flush_suffix")):
            self.runner.flush_suffix()
            if hasattr(self.runner, "_bump_diag"):
                self.runner._bump_diag("post_response_suffix_flushes")

    async def infer_shm(
        self,
        *,
        slot_idx: int | None = None,
        seq: int | None = None,
        generation: int | None = None,
        episode_id: str | None = None,
        temperature: float | None = None,
        action_temperature: float | None = None,
        timeout_s: float = 5.0,
    ):
        """Acquire one zero-copy SHM observation slot and stream action results."""
        if self.shm_receiver is None:
            raise RuntimeError("No SHM observation receiver is attached")
        if slot_idx is None:
            handle = self.shm_receiver.acquire_next(
                expected_episode_id=episode_id,
                expected_camera_keys=self._expected_camera_keys,
                timeout_s=timeout_s,
            )
            handle.temperature = temperature
            handle.action_temperature = action_temperature
        else:
            handle = self.shm_receiver.acquire_slot(
                slot_idx,
                expected_seq=seq,
                expected_generation=generation,
                expected_episode_id=episode_id,
                expected_camera_keys=self._expected_camera_keys,
                timeout_s=timeout_s,
                temperature=temperature,
                action_temperature=action_temperature,
            )
        try:
            async for event in self.infer(handle):
                yield event
        finally:
            if not handle.released:
                handle.release()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Serve one NVFP4 action session")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18060)
    parser.add_argument("--profile", choices=["oh-my-gah"], required=True)
    parser.add_argument("--max-clients", type=int, choices=[1], default=1)
    parser.add_argument("--mem-fraction", type=float, default=0.72)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    parser.add_argument("--max-image-tokens", type=int, default=4096)
    parser.add_argument("--max-text-tokens", type=int, default=2048)
    parser.add_argument("--action-top-k", type=int, default=os.environ.get("ORA_ACTION_TOP_K", "0"),
                        help="Limit positive-temperature action sampling to this many tokens (0 disables)")
    parser.add_argument("--shm-obs-ring", default=None)
    parser.add_argument("--shm-obs-verify-checksum", action="store_true")
    return parser.parse_args(argv)


async def serve_actor(runner, args):
    import serve
    from ora.inference.streaming.server import StreamingInferenceServer, StreamingServerCfg

    stream_srv_mod = sys.modules["ora.inference.streaming.server"]
    # Activate the 3-camera parallel pinned JPEG fallback hook unless explicitly opted out.
    prev_fast_pipe = os.environ.get("ORA_FAST_HOST_PIPE")
    if prev_fast_pipe is None:
        os.environ["ORA_FAST_HOST_PIPE"] = "1"
    try:
        install_fast_host_jpeg_hook(StreamingInferenceServer, stream_srv_mod)
    finally:
        if prev_fast_pipe is None:
            os.environ.pop("ORA_FAST_HOST_PIPE", None)
    install_shm_observation_hook(StreamingInferenceServer, stream_srv_mod)

    cfg = runner.policy.model_cfg
    state = runner.policy.norm_stats.state
    state_dim = len(state["q01"] if "q01" in state else state["mean"])
    shapes = tuple((*map(int, camera.split("=")[1].split("x")), 3) for camera in serve.DEFAULT_CAMERAS)
    processor = runner.policy.adapter.processor.image_processor

    def image_tokens(shape):
        return processor.get_number_of_image_patches(shape[0], shape[1], {}) // processor.merge_size**2

    verify_shm_checksum = bool(
        getattr(args, "shm_obs_verify_checksum", False)
        or os.environ.get("ORA_OBS_SHM_VERIFY_CHECKSUM") == "1"
    )
    backend = DirectBackend(
        runner,
        expected_camera_keys=serve.CAMERAS,
        expected_camera_shapes=None if args.max_image_tokens else shapes,
        expected_state_dim=state_dim,
        verify_shm_checksum=verify_shm_checksum,
    )
    shm_ring_name = getattr(args, "shm_obs_ring", None) or os.environ.get("ORA_OBS_SHM_RING")
    if shm_ring_name:
        backend.attach_shm_receiver(shm_ring_name, register_cuda_host=True)

    server = wrap_streaming_server_cls(StreamingInferenceServer)(
        backend,
        StreamingServerCfg(
            checkpoint_sha256="direct_actor", config_sha256="direct_actor", camera_keys=serve.CAMERAS,
            camera_shapes=shapes, state_dim=state_dim,
            action_space_id=serve.EMBODIMENT, action_horizon=cfg.emitted_action_horizon, action_dim=20,
            replan_stride=cfg.trained_replan_stride, action_start_offset_steps=cfg.trained_action_start_offset_steps,
            max_context_tokens=args.max_context_tokens, host=args.host, port=args.port,
            max_image_tokens=args.max_image_tokens or None,
        ),
        image_tokens=image_tokens,
    )
    try:
        await server.run()
    finally:
        backend.detach_shm_receiver()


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
        fast_w8a8_prefill=os.environ.get("ORA_MIXED_PREFILL_W8A8", "0") == "1",
        vit_w16a16=os.environ.get("ORA_VIT_W16A16", "1") == "1",
        verify_width=int(os.environ.get("ORA_VERIFY_WIDTH", "4")),
        target_rooted_verify=os.environ.get("ORA_TARGET_ROOTED_VERIFY") == "1",
        prefix_invariant_graph=os.environ.get("ORA_PREFIX_INVARIANT_GRAPH") == "1",
        action_top_k=int(getattr(args, "action_top_k", os.environ.get("ORA_ACTION_TOP_K", "0"))),
        vision_peer_socket=os.environ.get("ORA_VISION_PEER_SOCKET") or None,
        vision_peer_deadline_ms=float(os.environ.get("ORA_VISION_PEER_DEADLINE_MS", DEFAULT_VISION_PEER_DEADLINE_MS)),
        post_response_suffix=os.environ.get("ORA_POST_RESPONSE_SUFFIX", "1") == "1",
        max_text_tokens=int(getattr(args, "max_text_tokens", 2048)),
        prevent_repeats=os.environ.get("ORA_PREVENT_REPEATS", "1") == "1",
        adaptive_action_temperature=os.environ.get("ORA_ADAPTIVE_ACTION_TEMP", "1") == "1",
        base_action_temperature=float(os.environ.get("ORA_ACTION_TEMPERATURE", "0.05")),
    )
    with runner_cls(config) as runner:
        asyncio.run(serve_actor(runner, args))
