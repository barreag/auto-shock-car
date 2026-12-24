"""OEM-agnostic automotive shock-to-CAR benchmark."""

from auto_shock_car.schemas import (
    CarObservation,
    EdgarFilingRef,
    EdgarShockCandidate,
    GraphEdge,
    ModelEvalResult,
    OperationalImpactReceipt,
    ShockRecord,
    TickerRecord,
)

__version__ = "0.1.0"

__all__ = [
    "CarObservation",
    "EdgarFilingRef",
    "EdgarShockCandidate",
    "GraphEdge",
    "ModelEvalResult",
    "OperationalImpactReceipt",
    "ShockRecord",
    "TickerRecord",
    "__version__",
]
