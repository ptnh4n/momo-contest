"""SafePay Gatekeeper package (T03, T08, T09, T11, T12)."""

from ml.gatekeeper.inference import (
    GatekeeperPrediction,
    OnnxGatekeeper,
    TabularOnlyOnnxGatekeeper,
)

__all__ = [
    "GatekeeperPrediction",
    "OnnxGatekeeper",
    "TabularOnlyOnnxGatekeeper",
]

try:
    from ml.gatekeeper.model import SafePayGatekeeper, TabularOnlyGatekeeper
except ImportError:
    SafePayGatekeeper = None  # type: ignore[assignment,misc]
    TabularOnlyGatekeeper = None  # type: ignore[assignment,misc]
else:
    __all__.extend(["SafePayGatekeeper", "TabularOnlyGatekeeper"])
