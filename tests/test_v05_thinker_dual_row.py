# Copyright 2026 Shuo Rong
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for opt-in dual-row residual FP4 Thinker dispatch."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ora_ora.cli import _merge_role_env
from ora_ora.config import ThinkerConfig, load_deployment_config
from ora_ora.serving import overlay_hooks, sm120_static_dispatch as dispatch

FLAG = "ORA_THINKER_DUAL_ROW_FP4"
MODULE = "ORA_DUAL_ROW_FP4_MODULE"
MODEL_OPT = "sglang.srt.layers.quantization.modelopt_quant"


def _gemm_args(m=16, n=24576, k=4096):
    x = SimpleNamespace(shape=(m, k // 2))
    weight = SimpleNamespace(shape=(k // 2, n))
    return x, weight, object(), object(), object(), "bfloat16", n


class TestDualRowFP4(unittest.TestCase):
    def setUp(self):
        self.orig = Mock(return_value=object())
        self.provider = Mock(return_value=object())
        self.module = SimpleNamespace(fp4_gemm=self.orig)

    def install(self, **options):
        self.assertTrue(dispatch.install_dual_row_fp4_thinker_hook(
            self.module, provider_fn=self.provider, env={FLAG: "1", **options}
        ))

    def test_disabled_does_not_import_or_patch(self):
        with patch.object(dispatch, "import_module") as load:
            for env in ({}, {FLAG: "0"}, {"ORA_OPT_KERNELS": "1"}):
                with self.subTest(env=env):
                    self.assertFalse(dispatch.install_dual_row_fp4_thinker_hook(
                        self.module, env={MODULE: "example.kernel:run", **env}
                    ))
                    self.assertIs(self.module.fp4_gemm, self.orig)
                    self.assertFalse(dispatch.get_dual_row_fp4_stats(self.module)["active"])
            load.assert_not_called()

    def test_verify_forwards_same_weights_and_scales(self):
        self.install()
        args = _gemm_args(16)
        before = dispatch.get_dual_row_fp4_stats(self.module)
        self.assertIs(self.module.fp4_gemm(*args), self.provider.return_value)
        self.provider.assert_called_once_with(*args)
        self.assertIs(self.provider.call_args.args[1], args[1])
        self.orig.assert_not_called()
        self.assertEqual(before["hits"], 0)
        self.assertEqual(dispatch.get_dual_row_fp4_stats(self.module), {
            "active": True, "hits": 1, "mid_batch_hits": 1, "prefill_hits": 0,
            "fallbacks": 0, "provider_errors": 0,
        })

    def test_inclusive_window_skips_decode_and_prefill(self):
        self.install()
        for m in (*range(1, 9), 129, 1133):
            with self.subTest(m=m):
                args = _gemm_args(m)
                self.assertIs(self.module.fp4_gemm(*args), self.orig.return_value)
                self.orig.assert_called_with(*args)
        self.provider.assert_not_called()
        for m in (9, 64, 128):
            args = _gemm_args(m, n=4096, k=12288)
            self.assertIs(self.module.fp4_gemm(*args, "w4a4"), self.provider.return_value)
        stats = dispatch.get_dual_row_fp4_stats(self.module)
        self.assertEqual(stats["mid_batch_hits"], 3)
        self.assertEqual(stats["fallbacks"], 10)

    def test_prefill_is_independent_of_custom_verify_window(self):
        self.install(ORA_DUAL_ROW_FP4_MIN_M="12", ORA_DUAL_ROW_FP4_MAX_M="64", ORA_DUAL_ROW_FP4_PREFILL="1")
        for m in (12, 64, 129, 1024):
            self.assertIs(self.module.fp4_gemm(*_gemm_args(m)), self.provider.return_value)
        for m in (11, 65, 128):
            self.assertIs(self.module.fp4_gemm(*_gemm_args(m)), self.orig.return_value)
        stats = dispatch.get_dual_row_fp4_stats(self.module)
        self.assertEqual((stats["hits"], stats["mid_batch_hits"], stats["prefill_hits"]), (4, 2, 2))

    def test_alignment_uses_unpacked_k(self):
        config = dispatch.DualRowFP4DispatchConfig(enable_prefill=True)
        self.assertTrue(config.eligible(129, 4096, 4160))
        self.assertFalse(config.eligible(16, 4160, 4096))
        self.install()
        self.assertIs(self.module.fp4_gemm(*_gemm_args(k=4160)), self.provider.return_value)

    def test_unsupported_shape_or_quantization_bypasses_provider(self):
        self.install()
        for args in (
            _gemm_args(m=0), _gemm_args(n=0), _gemm_args(k=0),
            _gemm_args(n=4097), _gemm_args(k=4098), (*_gemm_args(), "w4a16"),
            (SimpleNamespace(shape=(16, 1, 2048)), *_gemm_args()[1:]),
        ):
            self.assertIs(self.module.fp4_gemm(*args), self.orig.return_value)
            self.orig.assert_called_with(*args)
        self.provider.assert_not_called()
        self.assertEqual(dispatch.get_dual_row_fp4_stats(self.module)["provider_errors"], 0)

    def test_provider_decline_error_and_recovery(self):
        self.install()
        self.provider.side_effect = [None, RuntimeError("unsupported layout"), self.provider.return_value]
        args = _gemm_args()
        names = ("input", "weight", "input_sf", "weight_sf", "alpha", "out_dtype", "out_features")
        kw = dict(zip(names, args))
        for _ in range(2):
            self.assertIs(self.module.fp4_gemm(**kw), self.orig.return_value)
            self.orig.assert_called_with(**kw)
        self.assertIs(self.module.fp4_gemm(**kw), self.provider.return_value)
        self.assertEqual(self.orig.call_count, 2)
        stats = dispatch.get_dual_row_fp4_stats(self.module)
        self.assertEqual((stats["hits"], stats["fallbacks"], stats["provider_errors"]), (1, 2, 1))

    def test_original_error_is_not_retried_or_swallowed(self):
        self.install()
        self.provider.return_value = None
        self.orig.side_effect = RuntimeError("original GEMM")
        args = _gemm_args()
        with self.assertRaisesRegex(RuntimeError, "original GEMM"):
            self.module.fp4_gemm(*args)
        self.orig.assert_called_once_with(*args)
        self.assertEqual(dispatch.get_dual_row_fp4_stats(self.module)["provider_errors"], 0)

    def test_dynamic_provider_is_resolved_once(self):
        env = {FLAG: "1", MODULE: "example.kernel:run"}
        with patch.dict(sys.modules, {"example.kernel": SimpleNamespace(run=self.provider)}):
            self.assertTrue(dispatch.install_dual_row_fp4_thinker_hook(self.module, env=env))
        self.assertIs(self.module.fp4_gemm(*_gemm_args()), self.provider.return_value)

    def test_missing_or_invalid_provider_leaves_original_intact(self):
        specs = ("", "invalid", "example.kernel:run", "example.kernel:missing", "absent_fp4_kernel:run")
        with patch.dict(sys.modules, {"example.kernel": SimpleNamespace(run=42)}), self.assertLogs(dispatch.logger):
            for spec in specs:
                with self.subTest(spec=spec):
                    self.assertFalse(dispatch.install_dual_row_fp4_thinker_hook(
                        self.module, env={FLAG: "1", MODULE: spec}
                    ))
                    self.assertIs(self.module.fp4_gemm, self.orig)
                    self.assertFalse(dispatch.get_dual_row_fp4_stats(self.module)["active"])

    def test_invalid_range_fails_soft(self):
        for value in ("invalid", "8", "129"):
            with self.subTest(value=value), self.assertLogs(dispatch.logger, level="WARNING"):
                self.assertFalse(dispatch.install_dual_row_fp4_thinker_hook(
                    self.module, provider_fn=self.provider, env={FLAG: "1", "ORA_DUAL_ROW_FP4_MAX_M": value}
                ))
                self.assertIs(self.module.fp4_gemm, self.orig)

    def test_install_and_uninstall_are_idempotent(self):
        self.install()
        hook = self.module.fp4_gemm
        self.install()
        self.assertIs(self.module.fp4_gemm, hook)
        self.assertTrue(dispatch.uninstall_dual_row_fp4_thinker_hook(self.module))
        self.assertFalse(dispatch.uninstall_dual_row_fp4_thinker_hook(self.module))
        self.assertIs(self.module.fp4_gemm, self.orig)
        self.assertFalse(dispatch.get_dual_row_fp4_stats(self.module)["active"])
        self.install()
        self.assertIs(self.module.fp4_gemm(*_gemm_args()), self.provider.return_value)

    def test_later_wrapper_is_neither_overwritten_nor_double_wrapped(self):
        self.install()
        hook = self.module.fp4_gemm
        later = Mock(wraps=hook)
        self.module.fp4_gemm = later
        self.assertFalse(dispatch.uninstall_dual_row_fp4_thinker_hook(self.module))
        self.assertFalse(dispatch.install_dual_row_fp4_thinker_hook(
            self.module, provider_fn=self.provider, env={FLAG: "1"}
        ))
        self.assertIs(self.module.fp4_gemm, later)
        self.module.fp4_gemm = hook
        self.assertTrue(dispatch.uninstall_dual_row_fp4_thinker_hook(self.module))
        self.assertIs(self.module.fp4_gemm, self.orig)

    def test_overlay_registration_is_opt_in_and_independent(self):
        for env in ({}, {FLAG: "0"}, {FLAG: "1", "ORA_OPT_KERNELS": "0"}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                with patch.object(overlay_hooks, "register_post_import_patch") as register:
                    overlay_hooks._install_opt_kernel_hooks()
                hooks = [c.args[1] for c in register.call_args_list if c.args[0] == MODEL_OPT]
                self.assertEqual(hooks, [overlay_hooks._patch_dual_row_fp4] if env.get(FLAG) == "1" else [])

    def test_overlay_preserves_static_decode_and_original_fallback(self):
        self.module.dual_row_fp4_gemm = self.provider
        self.module.flashinfer_fp4_gemm = Mock(return_value=object())
        with (
            patch.dict(os.environ, {FLAG: "1", "ORA_OPT_KERNELS": "1"}, clear=True),
            patch.object(dispatch, "_default_is_capturing", return_value=True),
            patch.object(dispatch, "_ACTIVE_DISPATCHER", None),
            patch.object(overlay_hooks, "register_post_import_patch") as register,
        ):
            overlay_hooks._install_opt_kernel_hooks()
            for item in register.call_args_list:
                if item.args[0] == MODEL_OPT:
                    item.args[1](self.module)
            self.assertIs(self.module.fp4_gemm(*_gemm_args(16)), self.provider.return_value)
            self.assertIs(self.module.fp4_gemm(*_gemm_args(1)), self.module.flashinfer_fp4_gemm.return_value)
            self.assertIs(self.module.fp4_gemm(*_gemm_args(256)), self.orig.return_value)
            self.assertTrue(dispatch.uninstall_dual_row_fp4_thinker_hook(self.module))
            self.assertIs(self.module.fp4_gemm(*_gemm_args(16)), self.orig.return_value)
            self.assertTrue(dispatch.uninstall_sglang_hook(self.module))
            self.assertIs(self.module.fp4_gemm, self.orig)


class TestThinkerConfiguration(unittest.TestCase):
    def load_yaml(self, text):
        with patch.object(Path, "read_text", return_value=text):
            return load_deployment_config("pair.yaml", env={})

    @patch.dict(os.environ, {}, clear=True)
    def test_only_enabled_nvfp4_thinker_exports_flag(self):
        self.assertIs(ThinkerConfig().dual_row_fp4, False)
        default = self.load_yaml("name: pair")
        disabled = self.load_yaml("thinker:\n  dual_row_fp4: false")
        enabled = self.load_yaml("thinker:\n  dual_row_fp4: true")
        self.assertIs(enabled.thinker.dual_row_fp4, True)
        for profile in ("ordinary", "oh-my-gah"):
            baseline = default.build_launch_plan(runtime_profile=profile)
            self.assertNotIn(FLAG, baseline["thinker"]["env"])
            self.assertEqual(baseline, disabled.build_launch_plan(runtime_profile=profile))
            plan = enabled.build_launch_plan(runtime_profile=profile)
            self.assertNotIn(FLAG, plan["actor"]["env"])
            self.assertEqual(plan["thinker"]["env"].pop(FLAG), "1")
            self.assertEqual(plan, baseline)
        enabled.apply_overrides(thinker_precision="fp8")
        self.assertNotIn(FLAG, enabled.build_launch_plan()["thinker"]["env"])

    @patch.dict(os.environ, {FLAG: "1"}, clear=True)
    def test_shell_opt_in_cannot_activate_actor_or_fp8(self):
        cfg = self.load_yaml("name: pair")
        plan = cfg.build_launch_plan()
        self.assertEqual(_merge_role_env(plan["actor"]["env"])[FLAG], "0")
        self.assertEqual(_merge_role_env(plan["thinker"]["env"])[FLAG], "1")
        cfg.apply_overrides(thinker_precision="fp8")
        self.assertEqual(_merge_role_env(cfg.build_launch_plan()["thinker"]["env"])[FLAG], "0")

    def test_flag_is_a_thinker_only_boolean(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            self.load_yaml('thinker:\n  dual_row_fp4: "false"')
        with self.assertRaisesRegex(ValueError, "actor"):
            self.load_yaml("actor:\n  dual_row_fp4: true")


if __name__ == "__main__":
    unittest.main()
