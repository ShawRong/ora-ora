"""Transfer versioned OGDN1 snapshots through atomic file replacement."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any
import uuid

from ora_ora.connectors.base import (
    ConnectorConfig,
    GdnStatePayload,
    StateConnector,
    TransferReceipt,
)

OGDN1_MAGIC = b"OGDN1\n"


def _safe_sid(session_id: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in session_id)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    _atomic_write_bytes(path, json.dumps(data, separators=(",", ":")).encode("utf-8"))


class Ogdn1FileConnector(StateConnector):
    """Portable OGDN1 fallback using atomic file replacement."""

    transport_name = "ogdn1_file"

    def __init__(self, config: ConnectorConfig | None = None) -> None:
        super().__init__(config or ConnectorConfig(transport=self.transport_name))
        self._shm_dir = self.config.resolved_shm_dir()
        self._shm_dir.mkdir(parents=True, exist_ok=True)

    def _state_path(self, session_id: str) -> Path:
        return self._shm_dir / f"state_{_safe_sid(session_id)}.bin"

    def _expect_path(self, session_id: str) -> Path:
        return self._shm_dir / f"expect_{_safe_sid(session_id)}.json"

    def _status_path(self, session_id: str) -> Path:
        return self._shm_dir / f"import_status_{_safe_sid(session_id)}.json"

    def export_state(self, payload: GdnStatePayload) -> TransferReceipt:
        t0 = time.perf_counter()
        payload.validate()
        header = {
            "version": 1,
            "session_id": payload.session_id,
            "seq": payload.seq,
            "source_seq": payload.source_seq,
            "gdn_mode": payload.gdn_mode,
            "conv_shape": list(payload.spec.conv_shape),
            "temporal_shape": list(payload.spec.temporal_shape),
            "conv_dtype": payload.spec.conv_dtype,
            "temporal_dtype": payload.spec.temporal_dtype,
            "conv_bytes": len(payload.conv_bytes),
            "temporal_bytes": len(payload.temporal_bytes),
            "sha256": payload.sha256,
        }
        hdr_line = (json.dumps(header, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        blob = OGDN1_MAGIC + hdr_line + payload.conv_bytes + payload.temporal_bytes
        _atomic_write_bytes(self._state_path(payload.session_id), blob)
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
        )

    def import_state(
        self,
        session_id: str,
        expected_seq: int,
        *,
        allow_stale_seq: bool | None = None,
    ) -> tuple[GdnStatePayload | None, TransferReceipt]:
        t0 = time.perf_counter()
        allow_stale = self.config.allow_stale_seq if allow_stale_seq is None else allow_stale_seq
        st_path = self._state_path(session_id)
        if not st_path.exists():
            receipt = TransferReceipt(
                ok=False,
                status="skipped_missing",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                import_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"Missing OGDN1 file: {st_path.name}",
            )
            _atomic_write_json(self._status_path(session_id), receipt.to_dict())
            return None, receipt

        raw = st_path.read_bytes()
        if not raw.startswith(OGDN1_MAGIC):
            receipt = TransferReceipt(
                ok=False,
                status="error_bad_magic",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                import_ms=(time.perf_counter() - t0) * 1000.0,
                error="File does not start with OGDN1 magic",
            )
            _atomic_write_json(self._status_path(session_id), receipt.to_dict())
            return None, receipt

        nl_idx = raw.find(b"\n", len(OGDN1_MAGIC))
        if nl_idx < 0:
            receipt = TransferReceipt(
                ok=False,
                status="error_malformed_header",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                import_ms=(time.perf_counter() - t0) * 1000.0,
                error="Missing newline after OGDN1 JSON header",
            )
            _atomic_write_json(self._status_path(session_id), receipt.to_dict())
            return None, receipt

        header = json.loads(raw[len(OGDN1_MAGIC) : nl_idx].decode("utf-8"))
        version = int(header.get("version", -1))
        if version != 1:
            receipt = TransferReceipt(
                ok=False,
                status="error_unsupported_version",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                import_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"Unsupported OGDN1 version: {version}",
            )
            _atomic_write_json(self._status_path(session_id), receipt.to_dict())
            return None, receipt

        hdr_sid = str(header.get("session_id") or "")
        if hdr_sid != session_id:
            receipt = TransferReceipt(
                ok=False,
                status="error_session_mismatch",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                import_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"OGDN1 session mismatch: expected={session_id!r}, got={hdr_sid!r}",
            )
            _atomic_write_json(self._status_path(session_id), receipt.to_dict())
            return None, receipt

        if (
            header.get("conv_shape") != list(self.config.spec.conv_shape)
            or header.get("temporal_shape") != list(self.config.spec.temporal_shape)
            or header.get("conv_dtype") != self.config.spec.conv_dtype
            or header.get("temporal_dtype") != self.config.spec.temporal_dtype
        ):
            receipt = TransferReceipt(
                ok=False,
                status="error_spec_mismatch",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                import_ms=(time.perf_counter() - t0) * 1000.0,
                error="OGDN1 shape/dtype header does not match connector GdnStateSpec",
            )
            _atomic_write_json(self._status_path(session_id), receipt.to_dict())
            return None, receipt

        seq = int(header.get("seq", -1))
        if seq != expected_seq and not allow_stale:
            receipt = TransferReceipt(
                ok=False,
                status="skipped_seq_mismatch",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                imported_seq=seq,
                import_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"OGDN1 seq mismatch: expected={expected_seq}, got={seq}",
            )
            _atomic_write_json(self._status_path(session_id), receipt.to_dict())
            return None, receipt

        conv_len = int(header.get("conv_bytes", -1))
        temp_len = int(header.get("temporal_bytes", -1))
        body = raw[nl_idx + 1 :]
        if conv_len != self.config.spec.conv_bytes or temp_len != self.config.spec.temporal_bytes or len(body) != conv_len + temp_len:
            receipt = TransferReceipt(
                ok=False,
                status="error_size_mismatch",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                imported_seq=seq,
                import_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"OGDN1 byte size mismatch: got {len(body)}, expected {self.config.spec.total_bytes}",
            )
            _atomic_write_json(self._status_path(session_id), receipt.to_dict())
            return None, receipt

        payload = GdnStatePayload(
            session_id=session_id,
            seq=seq,
            conv_bytes=body[:conv_len],
            temporal_bytes=body[conv_len : conv_len + temp_len],
            spec=self.config.spec,
            gdn_mode=str(header.get("gdn_mode", "correct")),
            source_seq=header.get("source_seq", seq),
        )
        expected_sha = str(header.get("sha256") or "")
        if self.config.verify_checksum:
            if not expected_sha:
                receipt = TransferReceipt(
                    ok=False,
                    status="error_missing_checksum",
                    transport=self.transport_name,
                    session_id=session_id,
                    expected_seq=expected_seq,
                    imported_seq=seq,
                    import_ms=(time.perf_counter() - t0) * 1000.0,
                    sha256=payload.sha256,
                    error="OGDN1 header missing required sha256 field while verify_checksum=True",
                )
                _atomic_write_json(self._status_path(session_id), receipt.to_dict())
                return None, receipt
            if payload.sha256 != expected_sha:
                receipt = TransferReceipt(
                    ok=False,
                    status="error_checksum_mismatch",
                    transport=self.transport_name,
                    session_id=session_id,
                    expected_seq=expected_seq,
                    imported_seq=seq,
                    import_ms=(time.perf_counter() - t0) * 1000.0,
                    sha256=payload.sha256,
                    error=f"OGDN1 SHA-256 mismatch: expected={expected_sha[:12]}, got={payload.sha256[:12]}",
                )
                _atomic_write_json(self._status_path(session_id), receipt.to_dict())
                return None, receipt

        receipt = TransferReceipt(
            ok=True,
            status="imported",
            transport=self.transport_name,
            session_id=session_id,
            expected_seq=expected_seq,
            imported_seq=seq,
            bytes_transferred=payload.total_bytes,
            import_ms=(time.perf_counter() - t0) * 1000.0,
            sha256=payload.sha256,
        )
        _atomic_write_json(self._status_path(session_id), receipt.to_dict())
        return payload, receipt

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
            "shm_dir": str(self._shm_dir),
            "requires_p2p": False,
        }
