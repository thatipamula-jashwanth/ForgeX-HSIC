from .lhsic import lhsic, lhsic_features
from .config import (
    SEED,
    K,
    SIGMA,
    USE_CORRELATION,
    BATCH_SIZE,
)

feature_score = lhsic
feature_importance = lhsic_features

__all__ = [
    "lhsic",
    "lhsic_features",
    "feature_score",
    "feature_importance",

    "SEED",
    "K",
    "SIGMA",
    "USE_CORRELATION",
    "BATCH_SIZE",
]

__version__ = "0.1.0"
