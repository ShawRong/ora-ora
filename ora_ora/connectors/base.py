"""Shared GDN snapshot layout and connector interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
import tempfile
from typing import Any

# Canonical Ora-9B 24-layer GDN dimensions (strictly O(1) w.r.t. context length)
ORA_GDN_NUM_LAYERS = 24
ORA_GDN_CONV_SHAPE: tuple[int, int, int] = (24, 8192, 3)       # bfloat16 -> 1,179,648 B
ORA_GDN_TEMPORAL_SHAPE: tuple[int, int, int, int] = (24, 32, 128, 128)  # float32 -> 50,331,648 B
ORA_GDN_CONV_DTYPE = "bfloat16"
ORA_GDN_TEMPORAL_DTYPE = "float32"

DTYPE_ITEMSIZE: dict[str, int] = {
    "float32": 4,
    "fp32": 4,
    "bfloat16": 2,
    "bf16": 2,
    "float16": 2,
    "fp16": 2,
    "uint8": 1,
}


def _prod(shape: tuple[int, ...]) -> int:
    return int(math.prod(shape))


@dataclass(frozen=True)
class GdnStateSpec:
    """Exact byte-layout specification for a single session's GDN recurrent state."""

    conv_shape: tuple[int, ...] = ORA_GDN_CONV_SHAPE
    temporal_shape: tuple[int, ...] = ORA_GDN_TEMPORAL_SHAPE
    conv_dtype: str = ORA_GDN_CONV_DTYPE
    temporal_dtype: str = ORA_GDN_TEMPORAL_DTYPE

    @property
    def conv_bytes(self) -> int:
        return _prod(self.conv_shape) * DTYPE_ITEMSIZE[self.conv_dtype]

    @property
    def temporal_bytes(self) -> int:
        return _prod(self.temporal_shape) * DTYPE_ITEMSIZE[self.temporal_dtype]

    @property
    def total_bytes(self) -> int:
        return self.conv_bytes + self.temporal_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "conv_shape": list(self.conv_shape),
            "temporal_shape": list(self.temporal_shape),
            "conv_dtype": self.conv_dtype,
            "temporal_dtype": self.temporal_dtype,
            "conv_bytes": self.conv_bytes,
            "temporal_bytes": self.temporal_bytes,
            "total_bytes": self.total_bytes,
        }


CANONICAL_ORA_GDN_SPEC = GdnStateSpec()


@dataclass
class GdnStatePayload:
    """Versioned O(1) GDN state snapshot for one streaming robot session."""

    session_id: str
    seq: int
    conv_bytes: bytes
    temporal_bytes: bytes
    spec: GdnStateSpec = field(default_factory=lambda: CANONICAL_ORA_GDN_SPEC)
    gdn_mode: str = "correct"
    source_seq: int | None = None
    sha256: str = ""

    def __post_init__(self) -> None:
        self.validate()
        if not self.sha256:
            self.sha256 = self.compute_sha256()
        if self.source_seq is None:
            self.source_seq = self.seq

    def validate(self) -> None:
        if not self.session_id:
            raise ValueError("session_id must be non-empty")
        if self.seq < 0:
            raise ValueError(f"seq must be >= 0, got {self.seq}")
        if len(self.conv_bytes) != self.spec.conv_bytes:
            raise ValueError(
                f"conv_bytes length mismatch: got {len(self.conv_bytes)}, "
                f"expected {self.spec.conv_bytes} for {self.spec.conv_shape} ({self.spec.conv_dtype})"
            )
        if len(self.temporal_bytes) != self.spec.temporal_bytes:
            raise ValueError(
                f"temporal_bytes length mismatch: got {len(self.temporal_bytes)}, "
                f"expected {self.spec.temporal_bytes} for {self.spec.temporal_shape} ({self.spec.temporal_dtype})"
            )

    def compute_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(self.conv_bytes)
        h.update(self.temporal_bytes)
        return h.hexdigest()

    @property
    def total_bytes(self) -> int:
        return len(self.conv_bytes) + len(self.temporal_bytes)


@dataclass
class TransferReceipt:
    """Fail-closed receipt returned by StateConnector export/import calls."""

    ok: bool
    status: str
    transport: str
    session_id: str
    expected_seq: int | None = None
    imported_seq: int | None = None
    bytes_transferred: int = 0
    export_ms: float = 0.0
    import_ms: float = 0.0
    sha256: str = ""
    slot_idx: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "transport": self.transport,
            "session_id": self.session_id,
            "expected_seq": self.expected_seq,
            "imported_seq": self.imported_seq,
            "bytes_transferred": self.bytes_transferred,
            "export_ms": round(self.export_ms, 4),
            "import_ms": round(self.import_ms, 4),
            "sha256": self.sha256,
            "slot_idx": self.slot_idx,
            "error": self.error,
        }


@dataclass
class ConnectorConfig:
    """Portable configuration for all GDN StateConnector backends."""

    transport: str = "auto"
    shm_dir: Path | None = None
    pair_id: str = "pair0"
    ring_slots: int = 4
    spec: GdnStateSpec = field(default_factory=lambda: CANONICAL_ORA_GDN_SPEC)
    verify_checksum: bool = True
    allow_stale_seq: bool = False
    enable_cuda_pin: bool = True

    def resolved_shm_dir(self) -> Path:
        if self.shm_dir is not None:
            return Path(self.shm_dir)
        env_dir = os.environ.get("ORA_GDN_SHM_DIR")
        if env_dir:
            return Path(env_dir)
        dev_shm = Path("/dev/shm")
        if dev_shm.is_dir() and os.access(dev_shm, os.W_OK):
            return dev_shm / "ora_ora_gdn"
        return Path(tempfile.gettempdir()) / "ora_ora_gdn"


class StateConnectorError(RuntimeError):
    """Base error for GDN StateConnector operations."""


class StateConnector(ABC):
    """Abstract SGLang-Omni-style connector for O(1) cross-GPU GDN state transfer."""

    transport_name: str = "abstract"

    def __init__(self, config: ConnectorConfig | None = None) -> None:
        self.config = config or ConnectorConfig(transport=self.transport_name)

    @abstractmethod
    def export_state(self, payload: GdnStatePayload) -> TransferReceipt:
        """Publish an Actor GDN snapshot for the given `(session_id, seq)`."""

    @abstractmethod
    def import_state(
        self,
        session_id: str,
        expected_seq: int,
        *,
        allow_stale_seq: bool | None = None,
    ) -> tuple[GdnStatePayload | None, TransferReceipt]:
        """Fetch and strictly verify a GDN snapshot matching `expected_seq`."""

    @abstractmethod
    def publish_expectation(
        self,
        session_id: str,
        expected_seq: int,
        *,
        allow_stale_seq: bool = False,
        gdn_mode: str = "correct",
    ) -> dict[str, Any]:
        """Atomically publish the expected sequence number before Thinker runs."""

    @abstractmethod
    def read_expectation(self, session_id: str) -> dict[str, Any] | None:
        """Read the latest published expectation for `session_id`."""

    @abstractmethod
    def capabilities(self) -> dict[str, Any]:
        """Return static/probed transport capabilities for diagnostics."""

    def close(self) -> None:
        """Release any open handles, mmap regions, or pinned host registrations."""

    def __enter__(self) -> StateConnector:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
