"""Pluggable O(1) GDN StateConnector implementations for ORA-ORA."""

from ora_ora.connectors.auto import (
    VALID_TRANSPORTS,
    TransportSelection,
    create_state_connector,
    select_transport,
)
from ora_ora.connectors.base import (
    CANONICAL_ORA_GDN_SPEC,
    ORA_GDN_CONV_DTYPE,
    ORA_GDN_CONV_SHAPE,
    ORA_GDN_NUM_LAYERS,
    ORA_GDN_TEMPORAL_DTYPE,
    ORA_GDN_TEMPORAL_SHAPE,
    ConnectorConfig,
    GdnStatePayload,
    GdnStateSpec,
    StateConnector,
    StateConnectorError,
    TransferReceipt,
)
from ora_ora.connectors.ogdn1_file import OGDN1_MAGIC, Ogdn1FileConnector
from ora_ora.connectors.pinned_shm import PinnedShmConnector

__all__ = [
    "CANONICAL_ORA_GDN_SPEC",
    "ORA_GDN_CONV_DTYPE",
    "ORA_GDN_CONV_SHAPE",
    "ORA_GDN_NUM_LAYERS",
    "ORA_GDN_TEMPORAL_DTYPE",
    "ORA_GDN_TEMPORAL_SHAPE",
    "OGDN1_MAGIC",
    "VALID_TRANSPORTS",
    "ConnectorConfig",
    "GdnStatePayload",
    "GdnStateSpec",
    "Ogdn1FileConnector",
    "PinnedShmConnector",
    "StateConnector",
    "StateConnectorError",
    "TransferReceipt",
    "TransportSelection",
    "create_state_connector",
    "select_transport",
]
