"""Select the GDN state transport."""

from __future__ import annotations

from dataclasses import dataclass
import os

from ora_ora.connectors.base import ConnectorConfig, StateConnector
from ora_ora.connectors.ogdn1_file import Ogdn1FileConnector
from ora_ora.connectors.pinned_shm import PinnedShmConnector

_BACKENDS = {"pinned_shm": PinnedShmConnector, "ogdn1_file": Ogdn1FileConnector}
VALID_TRANSPORTS = ("auto", *_BACKENDS)


@dataclass(frozen=True)
class TransportSelection:
    requested: str
    selected: str
    reason: str


def select_transport(requested: str | None = None) -> TransportSelection:
    if requested is None:
        requested = os.environ.get("ORA_GDN_TRANSPORT", "auto")
    req = requested.strip().lower()
    if req == "auto":
        return TransportSelection(req, "pinned_shm", "auto selected the pinned_shm ring")
    if req == "ogdn1_file":
        return TransportSelection(req, req, "explicit file-backed ogdn1_file fallback")
    if req == "pinned_shm":
        return TransportSelection(req, req, "explicit pinned_shm ring")
    raise ValueError(f"Unsupported ORA_GDN_TRANSPORT={req!r}; expected one of {VALID_TRANSPORTS}")


def create_state_connector(config: ConnectorConfig | None = None) -> tuple[StateConnector, TransportSelection]:
    cfg = config or ConnectorConfig()
    selection = select_transport(cfg.transport)
    return _BACKENDS[selection.selected](cfg), selection
