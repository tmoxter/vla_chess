import copy
from typing import Any, Final

import numpy as np
import numpy.typing as npt

ACTION_FEATURE: Final = "action"

# Statistics a new action entry gets: mean 0 and std 1 pass it through normalization unchanged,
# and every bound and quantile sits in the 0-1 range of a binary label.
_NEW_ENTRY_STATS: Final = {"mean": 0.0, "std": 1.0, "min": 0.0, "max": 1.0}
_NEW_ENTRY_QUANTILE: Final = 0.0


def widen_action_config(config: dict[str, Any], width: int) -> dict[str, Any]:
    """Declare a wider action in a SmolVLA policy config.

    Args:
        config: Parsed policy ``config.json``.
        width: New number of action entries. The added entries occupy slots the policy already
            predicts as padding, so the width must grow and stay within ``max_action_dim``.

    Returns:
        A copy of the config whose action feature has the new width.

    Raises:
        ValueError: If the width does not grow the action or exceeds ``max_action_dim``.
    """
    current = config["output_features"][ACTION_FEATURE]["shape"][0]
    if not current < width <= config["max_action_dim"]:
        raise ValueError(
            f"action width {width} must exceed the current {current} and fit "
            f"max_action_dim {config['max_action_dim']}"
        )
    widened = copy.deepcopy(config)
    widened["output_features"][ACTION_FEATURE]["shape"] = [width]
    return widened


def widen_processor_config(processor: dict[str, Any], width: int) -> dict[str, Any]:
    """Declare a wider action in a saved pre- or postprocessor pipeline.

    Args:
        processor: Parsed ``policy_preprocessor.json`` or ``policy_postprocessor.json``.
        width: New number of action entries.

    Returns:
        A copy of the pipeline in which every step that lists the action feature lists it with
        the new width.
    """
    widened = copy.deepcopy(processor)
    for step in widened["steps"]:
        features = step.get("config", {}).get("features", {})
        if ACTION_FEATURE in features:
            features[ACTION_FEATURE]["shape"] = [width]
    return widened


def widen_action_stats(
    stats: dict[str, npt.NDArray[Any]], width: int
) -> dict[str, npt.NDArray[Any]]:
    """Extend a normalizer's per-entry action statistics to a wider action.

    Args:
        stats: The normalizer's flat statistics, keyed ``<feature>.<statistic>``.
        width: New number of action entries.

    Returns:
        A copy of the statistics whose per-entry action vectors are ``width`` long: the existing
        entries unchanged, each new one with mean 0, std 1, min 0, max 1 and quantiles 0. Every
        other statistic, including the action's sample count, is copied as it is.

    Raises:
        ValueError: If an action vector is already ``width`` or more entries long.
    """
    widened = dict(stats)
    prefix = f"{ACTION_FEATURE}."
    for key, value in stats.items():
        if not key.startswith(prefix) or key == f"{prefix}count":
            continue
        current = value.shape[0]
        if current >= width:
            raise ValueError(f"{key} is {current} wide, not narrower than width {width}")
        name = key[len(prefix) :]
        fill = _NEW_ENTRY_STATS.get(name, _NEW_ENTRY_QUANTILE)
        added = np.full(width - current, fill, dtype=value.dtype)
        widened[key] = np.concatenate([value, added])
    return widened
