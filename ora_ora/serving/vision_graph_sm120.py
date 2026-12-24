#!/usr/bin/env python3
# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""Enable FA4 vision graph capture on SM120 with ORA_VISION_GRAPH_FA4=1."""
from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys
try:
    import torch  # type: ignore[import-not-found]
except ImportError:
    torch = None  # type: ignore[assignment]


def enabled() -> bool:
    return os.environ.get("ORA_VISION_GRAPH_FA4", "0") == "1"


def install_vision_tail_fa4(module) -> None:
    """Patch `one_model_vision_tail.VisionTailOwner.run` to allow `VisionFlash4Attention`."""
    cls = module.VisionTailOwner
    if getattr(cls, "_ora_fa4_patched", False):
        return

    orig_run = cls.run

    def run(self, x, cu_seqlens, cos, sin, metadata, grids):
        self.require_ready()
        if self.cache is None:
            from sglang.srt.layers.attention.vision import (
                VisionAttentionMetadata,
                VisionFlash3Attention,
                VisionFlash4Attention,
            )
            from sglang.srt.models.qwen3_vl import (
                Qwen3_VisionBlock,
                Qwen3VLMoeVisionModel,
            )

            model = self.model
            allowed_backends = (VisionFlash3Attention, VisionFlash4Attention)
            if (
                type(model) is not Qwen3VLMoeVisionModel
                or model.dtype != torch.bfloat16
                or model.use_data_parallel
                or any(type(block) is not Qwen3_VisionBlock for block in model.blocks)
                or any(
                    type(block.attn.qkv_backend) not in allowed_backends
                    or block.attn.tp_size != 1
                    or block.attn.aux_stream is not None
                    for block in model.blocks
                )
            ):
                raise module.UnsupportedCapture(
                    "Expected the BF16, unsharded, single-stream FA3/FA4 vision model."
                )
            self.cache = module.ExactTailCache(
                Qwen3VLMoeVisionModel._one_model_forward_tail,
                model,
                VisionAttentionMetadata,
                self.limits,
            )
            print(
                f"[vision_graph_sm120] unlocked ExactTailCache for {type(model.blocks[0].attn.qkv_backend).__name__}",
                file=sys.stderr,
                flush=True,
            )
        return self.cache.run(
            module.TailInputs(
                x, cu_seqlens, cos, sin, metadata, tuple(tuple(grid) for grid in grids)
            )
        )

    cls.run = run
    cls._ora_fa4_patched = True
    cls._ora_orig_run = orig_run


class _VisionTailFa4Finder(importlib.abc.MetaPathFinder):
    _TARGET = "sglang.srt.model_executor.one_model_vision_tail"

    def find_spec(self, name, path, target=None):
        if name != self._TARGET:
            return None
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec and spec.loader:
            orig_exec = spec.loader.exec_module

            def exec_module(mod):
                orig_exec(mod)
                install_vision_tail_fa4(mod)

            spec.loader.exec_module = exec_module
        return spec


def install_import_hook() -> bool:
    """Install import hook if `ORA_VISION_GRAPH_FA4=1`; safe to call multiple times."""
    if not enabled():
        return False
    mod = sys.modules.get(_VisionTailFa4Finder._TARGET)
    if mod is not None:
        install_vision_tail_fa4(mod)
        return True
    if not any(isinstance(f, _VisionTailFa4Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _VisionTailFa4Finder())
    return True
