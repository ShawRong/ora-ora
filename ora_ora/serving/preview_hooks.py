"""Optional SM120 hooks and realtime routing feedback for the preview profile."""

from pathlib import Path
from typing import Any


def install_vision(module: Any) -> None:
    cls = module.Qwen3VLMoeVisionModel
    original = cls.forward
    if getattr(cls, "_ora_vision_hook", False):
        return

    def forward(self, *args, **kwargs):
        if not getattr(self, "_ora_hybrid_fp8", False):
            from ora_ora.kernels.vit_fp8_sm120 import install_hybrid_fp8_vision

            try:
                if getattr(self, "deepstack_visual_indexes", None):
                    raise ValueError("Intermediate vision outputs require the upstream encoder")
                install_hybrid_fp8_vision(self)
            except (ImportError, ValueError) as exc:
                import logging

                logging.getLogger(__name__).warning("FP8 vision unavailable: %s", exc)
                self.forward = original.__get__(self)
        return original(self, *args, **kwargs)

    cls.forward = forward
    cls._ora_vision_hook = True


def install_norm(module: Any) -> None:
    import torch
    from ora_ora.kernels.fused_norm_nvfp4_sm120 import FusedNormQuantNVFP4SM120

    original = module.gemma_fused_add_rmsnorm
    if getattr(module, "_ora_norm_hook", False):
        return

    # AWQ projections must still apply their own pre-quantization scales.
    def fused(x, residual, weight, eps):
        if (x.is_cuda and x.ndim == 2 and x.shape[1] == 4096 and 0 < x.shape[0] <= 65535
                and x.dtype == torch.bfloat16 and torch.cuda.get_device_capability(x.device) == (12, 0)):
            try:
                FusedNormQuantNVFP4SM120.gemma_bf16(x, residual, weight, eps, out=(x, residual))
                return
            except ValueError:
                pass
        return original(x, residual, weight, eps)

    module.gemma_fused_add_rmsnorm = fused
    module._ora_norm_hook = True


# Attach the scheduler's pre-mask route to the matching observation's debug event.
def install_route_feedback(cls: type) -> None:
    original = cls.infer

    async def infer(self, observation):
        fields = None
        async for event in original(self, observation):
            if fields is None and self.session.turn:
                fields = {}
                path = Path(f"/dev/shm/ora_rt_{self.session.session_id}_{self.session.turn - 1}")
                if path.is_file():
                    probability, wanted, entropy = path.read_text().split()
                    path.unlink()
                    fields = {"server.p_think": float(probability), "server.want_think": bool(int(wanted)),
                              "server.action_entropy_h0": float(entropy)}
            if fields and hasattr(event, "fields"):
                event.fields.update(fields)
            yield event

    if not getattr(cls, "_ora_route_feedback", False):
        cls.infer = infer
        cls._ora_route_feedback = True
