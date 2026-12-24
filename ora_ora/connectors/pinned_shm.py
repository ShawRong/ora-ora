"""POSIX shared-memory ring for GDN snapshots. The serving overlay handles CUDA pinning."""

from __future__ import annotations

import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import time
from typing import Any
import uuid

from ora_ora.connectors.base import (
    ConnectorConfig,
    GdnStatePayload,
    StateConnector,
    StateConnectorError,
    TransferReceipt,
)

PINNED_SHM_MAGIC = b"OPSHM1\x00\x00"  # 8 bytes
HEADER_PAGE_BYTES = 4096
# Slot header layout (64 bytes per slot):
#   seq (q, 8) | source_seq (q, 8) | sid_hash (Q, 8) | conv_len (I, 4) |
#   temp_len (I, 4) | sha256_raw (32s, 32)
SLOT_META_FMT = "<qqQII32s"
SLOT_META_SIZE = struct.calcsize(SLOT_META_FMT)  # 64 bytes
# Ring header prefix (32 bytes): magic (8s), ring_slots (I), slot_stride (Q), write_epoch (Q), reserved (I)
RING_HDR_FMT = "<8sIQQI"
RING_HDR_SIZE = struct.calcsize(RING_HDR_FMT)


def _hash_sid(session_id: str) -> int:
    digest = hashlib.blake2b(session_id.encode("utf-8"), digest_size=8).digest()
    return struct.unpack("<Q", digest)[0]


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


class PinnedShmConnector(StateConnector):
    """Zero-allocation pre-mapped double/quad-buffered POSIX shm ring connector."""

    transport_name = "pinned_shm"

    def __init__(self, config: ConnectorConfig | None = None) -> None:
        super().__init__(config or ConnectorConfig(transport=self.transport_name))
        if self.config.ring_slots < 2 or self.config.ring_slots > 32:
            raise ValueError(f"ring_slots must be in [2, 32], got {self.config.ring_slots}")

        self._shm_dir = self.config.resolved_shm_dir()
        self._shm_dir.mkdir(parents=True, exist_ok=True)
        self._ring_path = self._shm_dir / f"ring_{self.config.pair_id}.bin"
        self._slot_stride = self.config.spec.total_bytes
        self._ring_total_bytes = HEADER_PAGE_BYTES + self.config.ring_slots * self._slot_stride
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._cuda_pinned = False
        self._init_ring()

    def _init_ring(self) -> None:
        existed = self._ring_path.exists() and self._ring_path.stat().st_size == self._ring_total_bytes
        self._fd = os.open(str(self._ring_path), os.O_RDWR | os.O_CREAT, 0o600)
        if not existed:
            os.ftruncate(self._fd, self._ring_total_bytes)
        self._mm = mmap.mmap(self._fd, self._ring_total_bytes, access=mmap.ACCESS_WRITE)
        if not existed or self._mm[:8] != PINNED_SHM_MAGIC:
            self._mm[:HEADER_PAGE_BYTES] = b"\x00" * HEADER_PAGE_BYTES
            struct.pack_into(
                RING_HDR_FMT,
                self._mm,
                0,
                PINNED_SHM_MAGIC,
                self.config.ring_slots,
                self._slot_stride,
                0,
                0,
            )
            # Initialize all slots to seq = -1 (unoccupied)
            for slot_idx in range(self.config.ring_slots):
                self._write_slot_meta(slot_idx, -1, -1, 0, 0, 0, b"\x00" * 32)
        self._cuda_pinned = self._try_cuda_pin()

    def _try_cuda_pin(self) -> bool:
        """Optionally pin mmap region when CUDA is active; clean no-op on CPU."""
        if not self.config.enable_cuda_pin:
            return False
        if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
            return False
        # Actual cudaHostRegister is invoked by the SGLang CUDA runtime overlay;
        # this pure-Python connector stays zero-GPU-call safe by default.
        return False

    def _slot_meta_offset(self, slot_idx: int) -> int:
        return RING_HDR_SIZE + slot_idx * SLOT_META_SIZE

    def _slot_data_offset(self, slot_idx: int) -> int:
        return HEADER_PAGE_BYTES + slot_idx * self._slot_stride

    def _write_slot_meta(
        self,
        slot_idx: int,
        seq: int,
        source_seq: int,
        sid_hash: int,
        conv_len: int,
        temp_len: int,
        sha256_raw: bytes,
    ) -> None:
        assert self._mm is not None
        struct.pack_into(
            SLOT_META_FMT,
            self._mm,
            self._slot_meta_offset(slot_idx),
            seq,
            source_seq,
            sid_hash,
            conv_len,
            temp_len,
            sha256_raw,
        )

    def _read_slot_meta(self, slot_idx: int) -> tuple[int, int, int, int, int, bytes]:
        assert self._mm is not None
        return struct.unpack_from(SLOT_META_FMT, self._mm, self._slot_meta_offset(slot_idx))

    def _expect_path(self, session_id: str) -> Path:
        safe_sid = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in session_id)
        return self._shm_dir / f"expect_{self.config.pair_id}_{safe_sid}.json"

    def export_state(self, payload: GdnStatePayload) -> TransferReceipt:
        if self._mm is None:
            raise StateConnectorError("PinnedShmConnector is closed")
        t0 = time.perf_counter()
        payload.validate()
        if payload.total_bytes > self._slot_stride:
            raise StateConnectorError(
                f"Payload {payload.total_bytes} B exceeds pre-allocated slot stride {self._slot_stride} B"
            )

        slot_idx = payload.seq % self.config.ring_slots
        data_off = self._slot_data_offset(slot_idx)
        conv_len = len(payload.conv_bytes)
        temp_len = len(payload.temporal_bytes)

        # Invalidate slot sequence before writing payload bytes (fail-closed against torn reads)
        self._write_slot_meta(slot_idx, -1, -1, 0, 0, 0, b"\x00" * 32)
        self._mm[data_off : data_off + conv_len] = payload.conv_bytes
        self._mm[data_off + conv_len : data_off + conv_len + temp_len] = payload.temporal_bytes

        sha_raw = bytes.fromhex(payload.sha256)
        sid_hash = _hash_sid(payload.session_id)
        self._write_slot_meta(
            slot_idx,
            payload.seq,
            payload.source_seq if payload.source_seq is not None else payload.seq,
            sid_hash,
            conv_len,
            temp_len,
            sha_raw,
        )
        export_ms = (time.perf_counter() - t0) * 1000.0
        return TransferReceipt(
            ok=True,
            status="exported",
            transport=self.transport_name,
            session_id=payload.session_id,
            expected_seq=payload.seq,
            imported_seq=payload.seq,
            bytes_transferred=payload.total_bytes,
            export_ms=export_ms,
            sha256=payload.sha256,
            slot_idx=slot_idx,
        )

    def import_state(
        self,
        session_id: str,
        expected_seq: int,
        *,
        allow_stale_seq: bool | None = None,
    ) -> tuple[GdnStatePayload | None, TransferReceipt]:
        if self._mm is None:
            raise StateConnectorError("PinnedShmConnector is closed")
        t0 = time.perf_counter()
        allow_stale = self.config.allow_stale_seq if allow_stale_seq is None else allow_stale_seq
        sid_hash = _hash_sid(session_id)

        # Primary O(1) direct slot lookup
        slot_idx = expected_seq % self.config.ring_slots
        seq, source_seq, found_sid_hash, conv_len, temp_len, sha_raw = self._read_slot_meta(slot_idx)

        if found_sid_hash != sid_hash or seq != expected_seq:
            # Scan ring for latest slot belonging to this session with seq <= expected_seq
            best_slot = None
            best_seq = -1
            latest_any_seq = -1
            for candidate in range(self.config.ring_slots):
                c_seq, c_src, c_sid, c_clen, c_tlen, c_sha = self._read_slot_meta(candidate)
                if c_sid == sid_hash:
                    if c_seq > latest_any_seq:
                        latest_any_seq = c_seq
                    if c_seq <= expected_seq and c_seq > best_seq:
                        best_seq = c_seq
                        best_slot = (candidate, c_seq, c_src, c_clen, c_tlen, c_sha)

            if latest_any_seq < 0:
                import_ms = (time.perf_counter() - t0) * 1000.0
                return None, TransferReceipt(
                    ok=False,
                    status="skipped_missing",
                    transport=self.transport_name,
                    session_id=session_id,
                    expected_seq=expected_seq,
                    imported_seq=None,
                    import_ms=import_ms,
                    error=f"No ring slot found for session={session_id}",
                )

            if not allow_stale or best_slot is None:
                import_ms = (time.perf_counter() - t0) * 1000.0
                return None, TransferReceipt(
                    ok=False,
                    status="skipped_seq_mismatch",
                    transport=self.transport_name,
                    session_id=session_id,
                    expected_seq=expected_seq,
                    imported_seq=best_seq if best_seq >= 0 else latest_any_seq,
                    import_ms=import_ms,
                    slot_idx=best_slot[0] if best_slot is not None else None,
                    error=f"Sequence mismatch: expected={expected_seq}, latest_in_ring={latest_any_seq}",
                )

            slot_idx, seq, source_seq, conv_len, temp_len, sha_raw = best_slot

        if conv_len != self.config.spec.conv_bytes or temp_len != self.config.spec.temporal_bytes:
            import_ms = (time.perf_counter() - t0) * 1000.0
            return None, TransferReceipt(
                ok=False,
                status="error_shape_mismatch",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                imported_seq=seq,
                import_ms=import_ms,
                slot_idx=slot_idx,
                error=f"Slot payload size mismatch ({conv_len}+{temp_len})",
            )

        data_off = self._slot_data_offset(slot_idx)
        conv_bytes = bytes(self._mm[data_off : data_off + conv_len])
        temp_bytes = bytes(self._mm[data_off + conv_len : data_off + conv_len + temp_len])

        # Re-read metadata to detect concurrent overwrite during copy
        seq_after, _, sid_after, _, _, _ = self._read_slot_meta(slot_idx)
        if seq_after != seq or sid_after != sid_hash:
            import_ms = (time.perf_counter() - t0) * 1000.0
            return None, TransferReceipt(
                ok=False,
                status="error_torn_read",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                imported_seq=seq_after,
                import_ms=import_ms,
                slot_idx=slot_idx,
                error="Ring slot overwritten concurrently during import",
            )

        expected_sha = sha_raw.hex()
        payload = GdnStatePayload(
            session_id=session_id,
            seq=seq,
            conv_bytes=conv_bytes,
            temporal_bytes=temp_bytes,
            spec=self.config.spec,
            source_seq=source_seq,
        )
        if self.config.verify_checksum and payload.sha256 != expected_sha:
            import_ms = (time.perf_counter() - t0) * 1000.0
            return None, TransferReceipt(
                ok=False,
                status="error_checksum_mismatch",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                imported_seq=seq,
                import_ms=import_ms,
                slot_idx=slot_idx,
                sha256=payload.sha256,
                error=f"SHA-256 mismatch: expected={expected_sha[:12]}, got={payload.sha256[:12]}",
            )

        import_ms = (time.perf_counter() - t0) * 1000.0
        return payload, TransferReceipt(
            ok=True,
            status="imported",
            transport=self.transport_name,
            session_id=session_id,
            expected_seq=expected_seq,
            imported_seq=seq,
            bytes_transferred=payload.total_bytes,
            import_ms=import_ms,
            sha256=payload.sha256,
            slot_idx=slot_idx,
        )

    def publish_expectation(
        self,
        session_id: str,
        expected_seq: int,
        *,
        allow_stale_seq: bool = False,
        gdn_mode: str = "correct",
    ) -> dict[str, Any]:
        record = {
            "session_id": session_id,
            "expected_seq": int(expected_seq),
            "allow_stale_seq": bool(allow_stale_seq),
            "gdn_mode": str(gdn_mode),
            "transport": self.transport_name,
            "published_at_ns": time.time_ns(),
        }
        _atomic_write_json(self._expect_path(session_id), record)
        return record

    def read_expectation(self, session_id: str) -> dict[str, Any] | None:
        path = self._expect_path(session_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def capabilities(self) -> dict[str, Any]:
        return {
            "transport": self.transport_name,
            "implementation_tier": "posix_mmap_ring_cpu",
            "ring_path": str(self._ring_path),
            "ring_slots": self.config.ring_slots,
            "slot_stride_bytes": self._slot_stride,
            "total_ring_bytes": self._ring_total_bytes,
            "cuda_host_pinned": self._cuda_pinned,
            "requires_p2p": False,
        }

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
