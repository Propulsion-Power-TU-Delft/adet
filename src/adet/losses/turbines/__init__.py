"""
Loss models: turbines.
"""

from .traupel import (
    TraupelEntropyLoss,
    TraupelOptimalSolidity,
    TraupelProfileLoss,
    TraupelThreeDLoss,
    traupel_bound_cond,
    traupel_equations,
)

__all__ = [
    'TraupelEntropyLoss',
    'TraupelOptimalSolidity',
    'TraupelProfileLoss',
    'TraupelThreeDLoss',
    'traupel_bound_cond',
    'traupel_equations',
]
