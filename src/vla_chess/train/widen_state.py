import copy
from typing import Any, Final

import numpy as np
import numpy.typing as npt

STATE_FEATURE: Final = "observation.state"
STATE_PROJ_WEIGHT: Final = "model.state_proj.weight"


def widen_state_config(config: dict[str, Any], width: int) -> dict[str, Any]:
    """Declare a wider state in a SmolVLA policy config.

    Args:
        config: Parsed policy ``config.json``.
        width: New number of state entries. The added entries occupy slots the policy pads
            with zeros, so the width must grow and stay within ``max_state_dim``.

    Returns:
        A copy of the config whose state feature has the new width.

    Raises:
        ValueError: If the width does not grow the state or exceeds ``max_state_dim``.
    """
    current = config["input_features"][STATE_FEATURE]["shape"][0]
    if not current < width <= config["max_state_dim"]:
        raise ValueError(
            f"state width {width} must exceed the current {current} and fit "
            f"max_state_dim {config['max_state_dim']}"
        )
    widened = copy.deepcopy(config)
    widened["input_features"][STATE_FEATURE]["shape"] = [width]
    return widened


def silence_state_inputs(
    weight: npt.NDArray[np.float32], first: int, last: int
) -> npt.NDArray[np.float32]:
    """Zero the state projection's weights for a span of state slots.

    A slot whose weights are zero contributes nothing to the state token, so a policy given
    new state entries in those slots behaves exactly as before until training moves them.

    Args:
        weight: State projection weight, shaped (hidden, max_state_dim).
        first: First slot to zero.
        last: Slot after the last one to zero.

    Returns:
        A copy of the weight with columns ``first`` to ``last - 1`` set to zero.

    Raises:
        ValueError: If the span is empty or outside the weight's columns.
    """
    if not 0 <= first < last <= weight.shape[1]:
        raise ValueError(f"columns {first}:{last} are not a span of {weight.shape[1]} columns")
    silenced = weight.copy()
    silenced[:, first:last] = 0
    return silenced
