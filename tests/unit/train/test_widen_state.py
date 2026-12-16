import numpy as np
import pytest

from vla_chess.train.widen_state import silence_state_inputs, widen_state_config


def _config(width: int) -> dict:
    return {
        "max_state_dim": 32,
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [width]},
            "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
        },
    }


def test_the_state_feature_takes_the_new_width() -> None:
    widened = widen_state_config(_config(6), 7)
    assert widened["input_features"]["observation.state"]["shape"] == [7]


def test_the_rest_of_the_config_is_untouched() -> None:
    config = _config(6)
    widened = widen_state_config(config, 7)
    assert widened["input_features"]["observation.images.camera1"] == {
        "type": "VISUAL",
        "shape": [3, 256, 256],
    }
    assert config["input_features"]["observation.state"]["shape"] == [6]


@pytest.mark.parametrize("width", [5, 6, 33])
def test_a_width_that_does_not_grow_into_the_padding_is_refused(width: int) -> None:
    with pytest.raises(ValueError, match="width"):
        widen_state_config(_config(6), width)


def test_the_new_input_columns_are_zeroed_and_the_rest_kept() -> None:
    rng = np.random.default_rng(0)
    weight = rng.normal(size=(4, 32)).astype(np.float32)
    silenced = silence_state_inputs(weight, 6, 7)
    assert np.all(silenced[:, 6] == 0)
    np.testing.assert_array_equal(silenced[:, :6], weight[:, :6])
    np.testing.assert_array_equal(silenced[:, 7:], weight[:, 7:])
    assert weight[:, 6].any()


@pytest.mark.parametrize(("first", "last"), [(7, 7), (8, 7), (6, 33), (-1, 7)])
def test_an_empty_or_out_of_range_column_span_is_refused(first: int, last: int) -> None:
    with pytest.raises(ValueError, match="columns"):
        silence_state_inputs(np.ones((4, 32), dtype=np.float32), first, last)
