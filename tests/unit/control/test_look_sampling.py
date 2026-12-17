import mujoco
import numpy as np
import pytest

from vla_chess.control.planner import MoveSpec
from vla_chess.control.sampling import LookKnobs, draw_look_qpos
from vla_chess.dataset.episode import move_scene_description
from vla_chess.grasp.look import LookInfeasible, square_visibility
from vla_chess.sim.positions import single_pawn_position
from vla_chess.sim.scene import (
    BIRDS_EYE_ARM_QPOS,
    DEFAULT_BOARD_POSE,
    PieceType,
    SceneIndex,
    build_scene,
    make_data,
)


def _scene(source: str, target: str) -> tuple[mujoco.MjModel, SceneIndex, mujoco.MjData]:
    move = MoveSpec(source=source, target=target, piece_type=PieceType.PAWN)
    description = move_scene_description(
        move, single_pawn_position(source), DEFAULT_BOARD_POSE, BIRDS_EYE_ARM_QPOS
    )
    model, index = build_scene(description)
    return model, index, make_data(model, index)


@pytest.mark.parametrize(("source", "target"), [("e7", "e6"), ("d7", "c6"), ("c5", "d4")])
def test_a_drawn_look_sees_both_squares(source: str, target: str) -> None:
    model, index, data = _scene(source, target)
    knobs = LookKnobs()
    qpos = draw_look_qpos(model, data, index, source, target, knobs, np.random.default_rng(0))
    for square in (source, target):
        assert square_visibility(model, data, index, square, qpos) >= knobs.min_visible


def test_the_same_seed_draws_the_same_look() -> None:
    model, index, data = _scene("d7", "d6")
    first = draw_look_qpos(model, data, index, "d7", "d6", LookKnobs(), np.random.default_rng(4))
    again = draw_look_qpos(model, data, index, "d7", "d6", LookKnobs(), np.random.default_rng(4))
    assert first == again


def test_seeds_spread_the_looks() -> None:
    model, index, data = _scene("d7", "d6")
    looks = {
        draw_look_qpos(model, data, index, "d7", "d6", LookKnobs(), np.random.default_rng(seed))
        for seed in range(4)
    }
    assert len(looks) == 4


# At the end of a move the pawn stands on the target; the look then ignores it on its source.
def test_an_end_look_lets_the_moved_piece_through() -> None:
    model, index, data = _scene("e7", "e6")
    pawn = index.piece_body_id["e7"]
    qpos = draw_look_qpos(
        model, data, index, "e7", "e6", LookKnobs(), np.random.default_rng(1), ignore=pawn
    )
    assert square_visibility(model, data, index, "e6", qpos, ignore=pawn) >= 0.9


def test_a_distribution_no_view_of_which_is_reachable_gives_up() -> None:
    model, index, data = _scene("d7", "d6")
    unreachable = LookKnobs(distance=(0.8, 0.9), max_draws=3)
    with pytest.raises(LookInfeasible, match="3 draws"):
        draw_look_qpos(model, data, index, "d7", "d6", unreachable, np.random.default_rng(0))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pitch_deg", (80.0, 70.0)),
        ("distance", (0.0, 0.2)),
        ("image_v", (-1.0, 0.5)),
        ("min_visible", 1.5),
        ("aim_jitter", -0.01),
        ("max_draws", 0),
    ],
)
def test_knobs_reject_a_distribution_that_is_not_one(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        LookKnobs(**{field: value})
