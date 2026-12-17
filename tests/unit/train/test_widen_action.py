import numpy as np
import pytest

from vla_chess.train.widen_action import (
    widen_action_config,
    widen_action_stats,
    widen_processor_config,
)


def _config(width: int) -> dict:
    return {
        "max_action_dim": 32,
        "output_features": {"action": {"type": "ACTION", "shape": [width]}},
        "input_features": {"observation.state": {"type": "STATE", "shape": [6]}},
    }


def _processor(width: int) -> dict:
    return {
        "name": "policy_postprocessor",
        "steps": [
            {
                "registry_name": "unnormalizer_processor",
                "config": {"features": {"action": {"type": "ACTION", "shape": [width]}}},
            },
            {"registry_name": "device_processor", "config": {"device": "cpu"}},
        ],
    }


def _stats() -> dict[str, np.ndarray]:
    names = ("mean", "std", "min", "max", "q01", "q50", "q99")
    stats = {f"action.{name}": np.arange(6, dtype=np.float32) + i for i, name in enumerate(names)}
    stats["action.count"] = np.array([100])
    stats["observation.state.mean"] = np.zeros(6, dtype=np.float32)
    return stats


def test_the_action_feature_takes_the_new_width() -> None:
    config = _config(6)
    widened = widen_action_config(config, 7)
    assert widened["output_features"]["action"]["shape"] == [7]
    assert config["output_features"]["action"]["shape"] == [6]
    assert widened["input_features"] == config["input_features"]


@pytest.mark.parametrize("width", [5, 6, 33])
def test_a_width_that_does_not_grow_into_the_padding_is_refused(width: int) -> None:
    with pytest.raises(ValueError, match="width"):
        widen_action_config(_config(6), width)


def test_every_processor_step_that_names_the_action_takes_the_new_width() -> None:
    processor = _processor(6)
    widened = widen_processor_config(processor, 7)
    assert widened["steps"][0]["config"]["features"]["action"]["shape"] == [7]
    assert widened["steps"][1] == processor["steps"][1]
    assert processor["steps"][0]["config"]["features"]["action"]["shape"] == [6]


# Mean 0 and std 1 leave the new entry as the policy produces it, and a 0-1 range bounds it.
def test_the_new_action_entries_get_identity_statistics() -> None:
    stats = _stats()
    widened = widen_action_stats(stats, 7)
    for key in ("action.mean", "action.std", "action.min", "action.max", "action.q50"):
        np.testing.assert_array_equal(widened[key][:6], stats[key])
        assert widened[key].dtype == stats[key].dtype
    assert widened["action.mean"][6] == 0.0
    assert widened["action.std"][6] == 1.0
    assert widened["action.min"][6] == 0.0
    assert widened["action.max"][6] == 1.0
    np.testing.assert_array_equal(widened["action.count"], stats["action.count"])
    np.testing.assert_array_equal(widened["observation.state.mean"], np.zeros(6))


def test_stats_that_are_already_wider_are_refused() -> None:
    with pytest.raises(ValueError, match="width"):
        widen_action_stats(_stats(), 6)
