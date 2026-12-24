"""In-memory mock StateConnector strictly for CPU unit tests (never imported by production code)."""

from __future__ import annotations

from typing import Any

from ora_ora.connectors.base import (
    ConnectorConfig,
    GdnStatePayload,
    StateConnector,
    TransferReceipt,
)


class InMemoryMockConnector(StateConnector):
    """Test-only in-process connector verifying the StateConnector contract on CPU."""

    transport_name = "mock_in_memory"

    def __init__(self, config: ConnectorConfig | None = None) -> None:
        super().__init__(config or ConnectorConfig(transport=self.transport_name))
        self._store: dict[tuple[str, int], GdnStatePayload] = {}
        self._expectations: dict[str, dict[str, Any]] = {}

    def export_state(self, payload: GdnStatePayload) -> TransferReceipt:
        payload.validate()
        self._store[(payload.session_id, payload.seq)] = payload
        return TransferReceipt(
            ok=True,
            status="exported",
            transport=self.transport_name,
            session_id=payload.session_id,
            expected_seq=payload.seq,
            imported_seq=payload.seq,
            bytes_transferred=payload.total_bytes,
            sha256=payload.sha256,
        )

    def import_state(
        self,
        session_id: str,
        expected_seq: int,
        *,
        allow_stale_seq: bool | None = None,
    ) -> tuple[GdnStatePayload | None, TransferReceipt]:
        payload = self._store.get((session_id, expected_seq))
        if payload is None:
            return None, TransferReceipt(
                ok=False,
                status="skipped_seq_mismatch",
                transport=self.transport_name,
                session_id=session_id,
                expected_seq=expected_seq,
                error=f"No mock state for ({session_id}, {expected_seq})",
            )
        return payload, TransferReceipt(
            ok=True,
            status="imported",
            transport=self.transport_name,
            session_id=session_id,
            expected_seq=expected_seq,
            imported_seq=payload.seq,
            bytes_transferred=payload.total_bytes,
            sha256=payload.sha256,
        )

    def publish_expectation(
        self,
        session_id: str,
        expected_seq: int,
        *,
        allow_stale_seq: bool = False,
        gdn_mode: str = "correct",
    ) -> dict[str, Any]:
        rec = {
            "session_id": session_id,
            "expected_seq": int(expected_seq),
            "allow_stale_seq": bool(allow_stale_seq),
            "gdn_mode": gdn_mode,
        }
        self._expectations[session_id] = rec
        return rec

    def read_expectation(self, session_id: str) -> dict[str, Any] | None:
        return self._expectations.get(session_id)

    def capabilities(self) -> dict[str, Any]:
        return {"transport": self.transport_name, "test_only": True}
