"""Unit tests for preview/action-spec zero-weight TemporalRepeat action speculation."""
from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ora_ora.cli import main as cli_main
from ora_ora.config import load_deployment_config
from ora_ora.serving import mtp_action_drafter

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(argv)
    return rc, buf.getvalue()


class TestActionSpecPreview(unittest.TestCase):
    def test_temporal_repeat_allowed_in_ordinary_and_oh_my_gah(self) -> None:
        cfg_path = str(REPO_ROOT / "configs" / "pair_2gpu_nvfp4_action_spec.yaml")
        for profile, expected_w8a8 in (("ordinary", "0"), ("oh-my-gah", "1")):
            with self.subTest(profile=profile), patch("sys.stderr", new_callable=io.StringIO):
                rc, out = _run_cli(["serve", "--profile", profile, "--config", cfg_path, "--dry-run"])
            self.assertEqual(rc, 0)
            plan = json.loads(out)
            self.assertTrue(plan["actor"]["mtp_enabled"])
            self.assertEqual(plan["actor"]["env"]["ORA_MTP_DRAFTER_CKPT"], "temporal_repeat")
            self.assertEqual(plan["actor"]["env"]["DFLASH_ACTION_SKIP"], "1")
            self.assertEqual(plan["actor"]["env"]["DFLASH_SHORT_BLOCK"], "6")
            self.assertEqual(plan["actor"]["env"]["ORA_MIXED_PREFILL_W8A8"], expected_w8a8)
            self.assertIn("--dflash", plan["actor"]["cmd"])

    def test_temporal_repeat_is_zero_weight_in_configured_checkpoints(self) -> None:
        cfg = load_deployment_config(REPO_ROOT / "configs" / "pair_2gpu_nvfp4.yaml")
        cfg.actor.mtp_drafter.enabled = True
        cfg.actor.mtp_drafter.checkpoint = "temporal_repeat"
        ckpts = cfg.configured_checkpoints()
        self.assertNotIn("temporal_repeat", ckpts)
        self.assertTrue(any(p.endswith("dflash2-nvfp4") for p in ckpts))

    def test_mtp_drafter_sentinel_helpers(self) -> None:
        self.assertTrue(mtp_action_drafter.is_temporal_repeat("temporal_repeat"))
        self.assertTrue(mtp_action_drafter.is_temporal_repeat("TEMPORAL_REPEAT"))
        self.assertFalse(mtp_action_drafter.is_temporal_repeat("/tmp/custom.safetensors"))


if __name__ == "__main__":
    unittest.main()
