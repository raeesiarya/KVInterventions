"""The conditions of the calibration checks that run on the recorded steps."""

import numpy as np

from kv_interventions.cache.conditions import Condition
from kv_interventions.trajectories.partition import Source

IDENTITY = "full_again"
PREFILL = "prefill"


def control_conditions(source: np.ndarray) -> list[Condition]:
    """Build the conditions for identity and positions.

    Args:
        source: The `Source` of every token of the prompt.

    Returns:
        The conditions `IDENTITY` and `PREFILL`.
    """
    p, s, o, n = (source == value for value in Source)
    history = p | s | o
    recompute = p | s | n
    return [
        Condition(IDENTITY, history | n, history, rerun=True),
        # Tokens outside of Recompute are not processed, so their positions do not matter.
        Condition(PREFILL, recompute, p | s, positions=np.maximum(np.cumsum(recompute) - 1, 0)),
    ]
