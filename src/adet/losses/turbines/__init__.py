"""
Loss models: turbines.
"""

from .traupel import (
    TraupelEntropyLoss,
    TraupelEntropyLossTip,
    TraupelOptimalSolidity,
    TraupelProfileLoss,
    TraupelThreeDLoss,
    TraupelThreeDLossAxialGap,
    TraupelTipClearanceLoss,
    traupel_bound_cond,
    traupel_equations,
)

__all__ = [
    'TraupelEntropyLoss',
    'TraupelEntropyLossTip',
    'TraupelOptimalSolidity',
    'TraupelProfileLoss',
    'TraupelThreeDLoss',
    'TraupelThreeDLossAxialGap',
    'TraupelTipClearanceLoss',
    'traupel_bound_cond',
    'traupel_equations',
]
