"""CPU-only unit tests for ORA-ORA O(1) GDN StateConnectors."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from ora_ora.connectors import (
    CANONICAL_ORA_GDN_SPEC,
    OGDN1_MAGIC,
    VALID_TRANSPORTS,
    ConnectorConfig,
    GdnStatePayload,
    GdnStateSpec,
    Ogdn1FileConnector,
    PinnedShmConnector,
    create_state_connector,
    select_transport,
)
from tests.mocks import InMemoryMockConnector

# Compact spec for fast CPU unit tests (exact same contract & dtypes as 51.51 MB canonical spec)
TEST_SPEC = GdnStateSpec(
    conv_shape=(2, 16, 3),        # 96 * 2 = 192 B
    temporal_shape=(2, 4, 8, 8),  # 512 * 4 = 2048 B
    conv_dtype="bfloat16",
    temporal_dtype="float32",
)


def _make_payload(sid: str, seq: int, seed_byte: int = 0x2A) -> GdnStatePayload:
    conv = bytes(((seed_byte + seq + i) % 256) for i in range(TEST_SPEC.conv_bytes))
    temp = bytes(((seed_byte * 3 + seq + i) % 256) for i in range(TEST_SPEC.temporal_bytes))
    return GdnStatePayload(
        session_id=sid,
        seq=seq,
        conv_bytes=conv,
        temporal_bytes=temp,
        spec=TEST_SPEC,
    )


class TestStateConnectors(unittest.TestCase):
    def test_01_canonical_ora_gdn_byte_budget(self) -> None:
        self.assertEqual(CANONICAL_ORA_GDN_SPEC.conv_bytes, 1_179_648)
        self.assertEqual(CANONICAL_ORA_GDN_SPEC.temporal_bytes, 50_331_648)
        self.assertEqual(CANONICAL_ORA_GDN_SPEC.total_bytes, 51_511_296)

    def test_02_pinned_shm_roundtrip_wraparound_and_seq_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = ConnectorConfig(
                transport="pinned_shm",
                shm_dir=Path(td),
                pair_id="test_pair",
                ring_slots=4,
                spec=TEST_SPEC,
                enable_cuda_pin=False,
            )
            with PinnedShmConnector(cfg) as actor, PinnedShmConnector(cfg) as thinker:
                # Explicitly reports honest CPU POSIX mmap tier (never fakes cuda_host_pinned=True)
                self.assertFalse(actor.capabilities()["cuda_host_pinned"])
                self.assertEqual(actor.capabilities()["implementation_tier"], "posix_mmap_ring_cpu")

                for seq in range(1, 21):
                    p_out = _make_payload("ep_spell_bair_s0", seq)
                    exp_rc = actor.export_state(p_out)
                    self.assertTrue(exp_rc.ok)
                    self.assertEqual(exp_rc.bytes_transferred, TEST_SPEC.total_bytes)

                    actor.publish_expectation("ep_spell_bair_s0", seq)
                    exp_meta = thinker.read_expectation("ep_spell_bair_s0")
                    self.assertIsNotNone(exp_meta)
                    assert exp_meta is not None
                    self.assertEqual(exp_meta["expected_seq"], seq)

                    p_in, imp_rc = thinker.import_state("ep_spell_bair_s0", seq)
                    self.assertTrue(imp_rc.ok)
                    self.assertIsNotNone(p_in)
                    assert p_in is not None
                    self.assertEqual(p_in.conv_bytes, p_out.conv_bytes)
                    self.assertEqual(p_in.temporal_bytes, p_out.temporal_bytes)
                    self.assertEqual(p_in.sha256, p_out.sha256)

                # Fail-closed sequence mismatch (requesting seq 21 when latest is 20)
                p_miss, rc_miss = thinker.import_state("ep_spell_bair_s0", 21)
                self.assertIsNone(p_miss)
                self.assertFalse(rc_miss.ok)
                self.assertEqual(rc_miss.status, "skipped_seq_mismatch")
                self.assertEqual(rc_miss.imported_seq, 20)

                # Explicit allow_stale_seq returns latest slot with seq <= expected_seq
                p_stale, rc_stale = thinker.import_state("ep_spell_bair_s0", 21, allow_stale_seq=True)
                self.assertTrue(rc_stale.ok)
                self.assertIsNotNone(p_stale)
                assert p_stale is not None
                self.assertEqual(p_stale.seq, 20)

                # Stale fallback must NEVER return a future seq > expected_seq (e.g. expected_seq=1 when ring has 17..20)
                p_future, rc_future = thinker.import_state("ep_spell_bair_s0", 1, allow_stale_seq=True)
                self.assertIsNone(p_future)
                self.assertEqual(rc_future.status, "skipped_seq_mismatch")

    def test_03_pinned_shm_detects_payload_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = ConnectorConfig(
                transport="pinned_shm",
                shm_dir=Path(td),
                pair_id="corrupt_test",
                ring_slots=4,
                spec=TEST_SPEC,
                enable_cuda_pin=False,
            )
            with PinnedShmConnector(cfg) as conn:
                p_out = _make_payload("ep_corrupt", 3)
                conn.export_state(p_out)
                off = conn._slot_data_offset(3 % cfg.ring_slots)
                assert conn._mm is not None
                conn._mm[off] = conn._mm[off] ^ 0xFF
                p_in, rc = conn.import_state("ep_corrupt", 3)
                self.assertIsNone(p_in)
                self.assertFalse(rc.ok)
                self.assertEqual(rc.status, "error_checksum_mismatch")

    def test_04_ogdn1_file_roundtrip_and_strict_header_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = ConnectorConfig(transport="ogdn1_file", shm_dir=Path(td), spec=TEST_SPEC)
            with Ogdn1FileConnector(cfg) as conn:
                p_out = _make_payload("ep_ogdn1", 7)
                rc_exp = conn.export_state(p_out)
                self.assertTrue(rc_exp.ok)

                p_in, rc_imp = conn.import_state("ep_ogdn1", 7)
                self.assertTrue(rc_imp.ok)
                self.assertIsNotNone(p_in)
                assert p_in is not None
                self.assertEqual(p_in.sha256, p_out.sha256)

                # Wrong seq rejected fail-closed
                p_bad, rc_bad = conn.import_state("ep_ogdn1", 8)
                self.assertIsNone(p_bad)
                self.assertEqual(rc_bad.status, "skipped_seq_mismatch")

                # Missing sha256 rejected when verify_checksum=True
                st_file = Path(td) / "state_ep_ogdn1.bin"
                raw = st_file.read_bytes()
                nl = raw.find(b"\n", len(OGDN1_MAGIC))
                hdr = json.loads(raw[len(OGDN1_MAGIC) : nl].decode("utf-8"))
                body = raw[nl + 1 :]
                hdr_no_sha = dict(hdr)
                hdr_no_sha.pop("sha256", None)
                st_file.write_bytes(OGDN1_MAGIC + (json.dumps(hdr_no_sha) + "\n").encode("utf-8") + body)
                _, rc_nosha = conn.import_state("ep_ogdn1", 7)
                self.assertEqual(rc_nosha.status, "error_missing_checksum")

                # Session ID mismatch rejected
                hdr_bad_sid = dict(hdr, session_id="other_session")
                st_file.write_bytes(OGDN1_MAGIC + (json.dumps(hdr_bad_sid) + "\n").encode("utf-8") + body)
                _, rc_sid = conn.import_state("ep_ogdn1", 7)
                self.assertEqual(rc_sid.status, "error_session_mismatch")

                # Corrupt last byte -> checksum failure
                st_file.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
                p_cor, rc_cor = conn.import_state("ep_ogdn1", 7)
                self.assertIsNone(p_cor)
                self.assertEqual(rc_cor.status, "error_checksum_mismatch")

    def test_05_in_memory_connector_roundtrip(self) -> None:
        mock_conn = InMemoryMockConnector(ConnectorConfig(spec=TEST_SPEC))
        p_out = _make_payload("ep_mock", 5)
        self.assertTrue(mock_conn.export_state(p_out).ok)
        p_in, rc = mock_conn.import_state("ep_mock", 5)
        self.assertTrue(rc.ok)
        assert p_in is not None
        self.assertEqual(p_in.sha256, p_out.sha256)

    def test_06_transport_selection_and_factory(self) -> None:
        expected = {"auto": PinnedShmConnector, "pinned_shm": PinnedShmConnector, "ogdn1_file": Ogdn1FileConnector}
        self.assertCountEqual(VALID_TRANSPORTS, expected)
        for mode, backend in expected.items():
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                cfg = ConnectorConfig(transport=mode, shm_dir=Path(td), spec=TEST_SPEC, enable_cuda_pin=False)
                conn, selection = create_state_connector(cfg)
                with conn:
                    self.assertIsInstance(conn, backend)
                    self.assertEqual(selection.requested, mode)
                    self.assertEqual(selection.selected, conn.transport_name)
        with self.assertRaises(ValueError):
            select_transport("unknown")


if __name__ == "__main__":
    unittest.main()
