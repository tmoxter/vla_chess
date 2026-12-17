import numpy as np
import pytest

from vla_chess.sim.scene import DEFAULT_APPEARANCE, DEFAULT_BOARD_POSE, Appearance
from vla_chess.sim.variation import SceneVariation, VariationKnobs, sample_variation

KNOBS = VariationKnobs(square_pitch=0.05, piece_scale=0.07, shade=0.10, tint=0.03)


def _shades(appearance: Appearance) -> list[tuple[float, float, float, float]]:
    return [
        appearance.light_square_rgba,
        appearance.dark_square_rgba,
        appearance.board_base_rgba,
        appearance.white_piece_rgba,
        appearance.black_piece_rgba,
    ]


def test_no_knobs_draw_the_nominal_scene() -> None:
    variation = sample_variation(VariationKnobs(), np.random.default_rng(0))
    assert variation == SceneVariation(
        square_pitch=DEFAULT_BOARD_POSE.square_pitch,
        piece_scale=1.0,
        appearance=DEFAULT_APPEARANCE,
    )


def test_sizes_stay_inside_their_relative_ranges() -> None:
    for seed in range(200):
        variation = sample_variation(KNOBS, np.random.default_rng(seed))
        ratio = variation.square_pitch / DEFAULT_BOARD_POSE.square_pitch
        assert 0.95 <= ratio <= 1.05
        assert 0.93 <= variation.piece_scale <= 1.07


def test_sizes_spread_over_their_ranges() -> None:
    draws = [sample_variation(KNOBS, np.random.default_rng(seed)) for seed in range(200)]
    scales = [v.piece_scale for v in draws]
    assert min(scales) < 0.95 and max(scales) > 1.05


def test_every_shade_stays_near_its_nominal_colour_and_opaque() -> None:
    for seed in range(200):
        variation = sample_variation(KNOBS, np.random.default_rng(seed))
        for drawn, nominal in zip(
            _shades(variation.appearance), _shades(DEFAULT_APPEARANCE), strict=True
        ):
            assert drawn[3] == 1.0
            for value, base in zip(drawn[:3], nominal[:3], strict=True):
                assert 0.0 <= value <= 1.0
                assert abs(value - base) <= 0.10 * base + 0.03 + 1e-9


def test_each_surface_draws_its_own_shade() -> None:
    variation = sample_variation(KNOBS, np.random.default_rng(3))
    light, nominal = variation.appearance.light_square_rgba, DEFAULT_APPEARANCE.light_square_rgba
    dark, nominal_dark = variation.appearance.dark_square_rgba, DEFAULT_APPEARANCE.dark_square_rgba
    assert light[0] / nominal[0] != pytest.approx(dark[0] / nominal_dark[0])


def test_the_same_seed_draws_the_same_scene() -> None:
    first = sample_variation(KNOBS, np.random.default_rng(7))
    assert sample_variation(KNOBS, np.random.default_rng(7)) == first


@pytest.mark.parametrize("field", ["square_pitch", "piece_scale", "shade", "tint"])
def test_a_negative_knob_is_rejected(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        VariationKnobs(**{field: -0.01})


def test_a_knob_that_could_shrink_a_size_to_nothing_is_rejected() -> None:
    with pytest.raises(ValueError, match="piece_scale"):
        VariationKnobs(piece_scale=1.0)
