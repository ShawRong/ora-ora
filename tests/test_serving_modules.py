"""CPU-only unit tests for `ora_ora/serving/` GPU modules and SM120 dispatch."""

from __future__ import annotations

import ast
from importlib import import_module
from importlib.util import resolve_name
import json
import os
from pathlib import Path
import py_compile
import tempfile
import unittest
from unittest.mock import patch

from ora_ora.serving import (
    DEFAULT_DISPATCH_JSON,
    Sm120StaticDispatcher,
    inspect_serving_runtime,
    is_ora_opt_kernels_enabled,
)
from ora_ora.serving import overlay_hooks, vision_graph_sm120

SERVING_DIR = Path(__file__).resolve().parent.parent / "ora_ora" / "serving"


class TestServingModules(unittest.TestCase):
    # Check lazy imports without loading PyTorch or Triton on CPU-only hosts.
    def test_serving_package_import_targets_exist(self) -> None:
        gpu_modules = {"async_overlap_runtime", "fsq_gpu_decode", "gdn_transport_ring", "splitk_w8a16_sm120"}
        for source in SERVING_DIR.glob("*.py"):
            for node in ast.walk(ast.parse(source.read_text(), filename=str(source))):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("ora_ora."):
                            import_module(alias.name)
                if not isinstance(node, ast.ImportFrom):
                    continue
                name = resolve_name("." * node.level + (node.module or ""), "ora_ora.serving")
                if name.split(".")[0] != "ora_ora":
                    continue
                for alias in node.names:
                    with self.subTest(source=source.name, line=node.lineno, target=alias.name):
                        target = name.rsplit(".", 1)[-1]
                        if target in gpu_modules:
                            tree = ast.parse((SERVING_DIR / f"{target}.py").read_text())
                            self.assertIn(alias.name, {getattr(n, "name", None) for n in tree.body})
                        elif name == "ora_ora.serving" and alias.name in gpu_modules:
                            self.assertTrue((SERVING_DIR / f"{alias.name}.py").is_file())
                        else:
                            self.assertTrue(hasattr(import_module(name), alias.name))

    def test_overlay_resolves_transport(self) -> None:
        for mode, expected in (("auto", "pinned_shm"), ("pinned_shm", "pinned_shm"), ("ogdn1_file", "ogdn1_file")):
            with self.subTest(mode=mode), patch.dict(os.environ, {"ORA_GDN_TRANSPORT": mode}):
                self.assertEqual(overlay_hooks._get_gdn_transport_mode(), expected)
        with patch.dict(os.environ, {"ORA_GDN_TRANSPORT": "unknown"}), self.assertRaises(ValueError):
            overlay_hooks._get_gdn_transport_mode()

    def test_01_all_serving_modules_compile_cleanly_on_cpu(self) -> None:
        expected = [
            "runtime.py",
            "overlay_hooks.py",
            "overlay_installer.py",
            "gdn_transport_ring.py",
            "sm120_static_dispatch.py",
            "splitk_w8a16_sm120.py",
            "vision_graph_sm120.py",
            "fsq_gpu_decode.py",
            "async_overlap_runtime.py",
        ]
        with tempfile.TemporaryDirectory() as td:
            for name in expected:
                src = SERVING_DIR / name
                self.assertTrue(src.is_file(), f"Missing serving module: {name}")
                py_compile.compile(str(src), cfile=str(Path(td) / f"{name}c"), doraise=True)

    def test_02_dispatch_sm120_json_and_static_dispatcher_rules(self) -> None:
        self.assertTrue(DEFAULT_DISPATCH_JSON.is_file())
        data = json.loads(DEFAULT_DISPATCH_JSON.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "ora_sm120_static_dispatch_v1")
        self.assertEqual(data["silu_fp4_quant_fusion_policy"]["nvfp4_awq"], "disabled")
        self.assertEqual(len(data["rules"]), 4)
        self.assertEqual(len(data["fp8_rules"]), 13)
        for group in ("rules", "fp8_rules"):
            self.assertEqual(len({rule["rule_id"] for rule in data[group]}), len(data[group]))

        # ORA_OPT_KERNELS=0 -> disabled
        self.assertFalse(is_ora_opt_kernels_enabled(env={"ORA_OPT_KERNELS": "0"}))
        self.assertTrue(is_ora_opt_kernels_enabled(env={"ORA_OPT_KERNELS": "1"}))

        disp_off = Sm120StaticDispatcher(DEFAULT_DISPATCH_JSON, env={"ORA_OPT_KERNELS": "0"})
        self.assertEqual(disp_off.select_fp4_backend(1, 24576, 4096, is_capturing=True)[0], "cutlass")
        self.assertEqual(disp_off.select_fp8_backend(1, 64, 4096, is_capturing=True)[0], "sgl_fp8_scaled_mm")

        disp = Sm120StaticDispatcher(DEFAULT_DISPATCH_JSON, env={"ORA_OPT_KERNELS": "1"})

        # NVFP4: eager mode MUST stay cutlass (never cute-dsl!)
        self.assertEqual(disp.select_fp4_backend(1, 24576, 4096, is_capturing=False)[0], "cutlass")
        # NVFP4: Graph capture M in {1, 5} -> cute-dsl
        self.assertEqual(disp.select_fp4_backend(1, 24576, 4096, is_capturing=True)[0], "cute-dsl")
        self.assertEqual(disp.select_fp4_backend(5, 4096, 12288, is_capturing=True)[0], "cute-dsl")
        # NVFP4: Prefill M=1133 stays cutlass even inside capture
        self.assertEqual(disp.select_fp4_backend(1133, 24576, 4096, is_capturing=True)[0], "cutlass")

        # FP8: M=1/5 in_proj_ba & attn_qkv (10240, 4096) work in BOTH eager & capture; large-N prefill stays sgl_fp8_scaled_mm
        self.assertEqual(disp.select_fp8_backend(1, 64, 4096, is_capturing=False)[0], "splitk_w8a16_sm120")
        self.assertEqual(disp.select_fp8_backend(1, 10240, 4096, is_capturing=False)[0], "splitk_w8a16_sm120")
        self.assertEqual(disp.select_fp8_backend(5, 10240, 4096, is_capturing=True)[0], "ora_row_gemm_w8a16")
        self.assertEqual(disp.select_fp8_backend(5, 64, 4096, is_capturing=True)[0], "splitk_w8a16_sm120")
        self.assertEqual(disp.select_fp8_backend(1133, 24576, 4096, is_capturing=True)[0], "sgl_fp8_scaled_mm")

    def test_03_runtime_inspector_detects_overlays_and_vision_flag(self) -> None:
        self.assertFalse(vision_graph_sm120.enabled())
        rt = inspect_serving_runtime(ora_serve_script="/nonexistent/serve.py")
        self.assertTrue(rt.gdn_ring_overlay_available)
        self.assertTrue(rt.sm120_dispatch_overlay_available)
        self.assertFalse(rt.ready)


if __name__ == "__main__":
    unittest.main()
