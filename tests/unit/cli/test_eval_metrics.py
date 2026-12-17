import argparse

import numpy as np
import pytest

from vla_chess.cli.eval_metrics import (
    displaced_pieces,
    observed_state,
    predicts_done,
    rollout_board,
    rollout_start,
    sweep_board,
    sweep_moves,
    sweep_specs,
    takes_start_flag,
)
from vla_chess.cli.generate_dataset import (
    EXP2_TRAINED_MOVES,
    SINGLE_PAWN_INSTRUCTION,
    one_step_moves,
)
from vla_chess.control.sampling import StartKnobs
from vla_chess.sim.positions import NeighbourKnobs, pawns_position, placement_on
from vla_chess.sim.scene import BIRDS_EYE_ARM_QPOS


def _args(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "moves": None,
        "trained_one_step": False,
        "source": None,
        "target": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_a_single_move_is_named_by_its_squares() -> None:
    assert sweep_moves(_args(source="d7", target="d6")) == [("d7", "d6")]


def test_a_move_list_is_parsed_in_order() -> None:
    assert sweep_moves(_args(moves="c7:c6,d7:d6")) == [("c7", "c6"), ("d7", "d6")]


def test_the_trained_one_step_pool_is_every_funnel_push_of_one_square() -> None:
    moves = sweep_moves(_args(trained_one_step=True))
    assert moves == one_step_moves(EXP2_TRAINED_MOVES)
    assert len(moves) == 20


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"moves": "c7:c6", "source": "d7", "target": "d6"},
        {"moves": "c7:c6", "trained_one_step": True},
        {"source": "d7"},
    ],
)
def test_the_moves_must_be_named_exactly_one_way(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        sweep_moves(_args(**overrides))


def test_sweep_specs_carry_the_single_task_instruction_by_default() -> None:
    specs = sweep_specs([("d7", "d6"), ("e7", "e6")], square_task=False)
    assert [s.instruction() for s in specs] == [SINGLE_PAWN_INSTRUCTION] * 2


def test_sweep_specs_name_their_squares_under_the_square_task() -> None:
    specs = sweep_specs([("d7", "d6"), ("e7", "e6")], square_task=True)
    assert [(s.source, s.target) for s in specs] == [("d7", "d6"), ("e7", "e6")]
    assert [s.instruction() for s in specs] == [
        "move the pawn from d7 to d6",
        "move the pawn from e7 to e6",
    ]


def test_a_sweep_board_is_the_lone_pawn_unless_shared() -> None:
    assert sweep_board([("d7", "d6"), ("e7", "e6")], shared=False) is None


def test_a_shared_sweep_board_stands_a_pawn_on_every_source() -> None:
    board = sweep_board([("d7", "d6"), ("e7", "e6")], shared=True)
    assert board is not None
    assert [p.square for p in board] == ["d7", "e7"]


def test_pieces_that_stayed_within_the_tolerance_are_not_displaced() -> None:
    start = {"e7": np.zeros(3)}
    assert displaced_pieces(start, {"e7": np.array([0.004, 0.0, 0.0])}, tolerance=0.005) == ()


def test_pieces_that_moved_past_the_tolerance_are_displaced_in_order() -> None:
    start = {"c7": np.zeros(3), "e7": np.zeros(3), "f7": np.zeros(3)}
    now = {"c7": np.array([0.0, 0.02, 0.0]), "e7": np.zeros(3), "f7": np.array([0.0, 0.0, 0.01])}
    assert displaced_pieces(start, now, tolerance=0.005) == ("c7", "f7")


def test_a_rollout_board_without_jitter_is_the_sweep_board_or_the_lone_pawn() -> None:
    assert rollout_board("d7", "d6", None, 0.0, 3) == pawns_position(["d7"])
    shared = pawns_position(["d7", "e7"])
    assert rollout_board("d7", "d6", shared, 0.0, 3) == shared


def test_a_jittered_rollout_board_is_drawn_per_rollout_and_reproducible() -> None:
    shared = pawns_position(["d7", "e7"])
    first = rollout_board("d7", "d6", shared, 0.006, 3)
    assert first == rollout_board("d7", "d6", shared, 0.006, 3)
    assert first != rollout_board("d7", "d6", shared, 0.006, 4)
    assert [p.square for p in first] == ["d7", "e7"]
    assert all(0.0 < np.hypot(*p.offset) <= 0.006 for p in first)


def test_a_rollout_board_with_neighbours_is_a_legal_layout_drawn_per_rollout() -> None:
    knobs = NeighbourKnobs()
    first = rollout_board("d7", "d6", None, 0.006, 3, neighbours=knobs)
    assert first == rollout_board("d7", "d6", None, 0.006, 3, neighbours=knobs)
    assert first != rollout_board("d7", "d6", None, 0.006, 4, neighbours=knobs)
    assert len(first) > 3
    assert placement_on(first, "d7").piece_type.value == "pawn"
    assert "d6" not in {p.square for p in first}
    assert all(0.0 < np.hypot(*p.offset) <= 0.006 for p in first)


def test_a_rollout_board_refuses_neighbours_on_a_fixed_sweep_board() -> None:
    with pytest.raises(ValueError):
        rollout_board("d7", "d6", pawns_position(["d7"]), 0.0, 0, neighbours=NeighbourKnobs())


LIMITS = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (-1.6, 1.6), (-3.0, 3.0))


def test_a_rollout_starts_at_rest_without_start_knobs() -> None:
    assert rollout_start(3, None, LIMITS) is None


def test_a_rollout_start_is_drawn_per_rollout_and_reproducible() -> None:
    knobs = StartKnobs(spread=0.2)
    starts = [rollout_start(i, knobs, LIMITS) for i in range(5)]
    assert all(start is not None for start in starts)
    assert len(set(starts)) == 5
    assert starts == [rollout_start(i, knobs, LIMITS) for i in range(5)]
    offsets = np.array(starts) - np.array(BIRDS_EYE_ARM_QPOS)
    assert np.all(np.abs(offsets) <= 0.2)


@pytest.mark.parametrize(("width", "flagged"), [(6, False), (7, True)])
def test_the_state_width_says_whether_the_policy_reads_the_start_flag(
    width: int, flagged: bool
) -> None:
    assert takes_start_flag(width) is flagged


def test_a_state_width_with_no_known_layout_is_refused() -> None:
    with pytest.raises(ValueError, match="8"):
        takes_start_flag(8)


@pytest.mark.parametrize(("width", "said"), [(6, False), (7, True)])
def test_the_action_width_says_whether_the_policy_predicts_done(width: int, said: bool) -> None:
    assert predicts_done(width) is said


def test_an_action_width_with_no_known_layout_is_refused() -> None:
    with pytest.raises(ValueError, match="8"):
        predicts_done(8)


STATE = np.array([0.1, -1.2, 0.3, 1.5, -1.5, 12.0])


def test_a_policy_without_the_flag_observes_the_bare_state() -> None:
    np.testing.assert_array_equal(observed_state(STATE, 1.0, start_flag=False, hold=None), STATE)


def test_a_flagged_policy_observes_the_live_flag_after_the_state() -> None:
    observed = observed_state(STATE, 0.0, start_flag=True, hold=None)
    np.testing.assert_array_equal(observed, [*STATE, 0.0])


@pytest.mark.parametrize("hold", [0.0, 1.0])
def test_a_held_flag_replaces_the_live_one(hold: float) -> None:
    observed = observed_state(STATE, 1.0 - hold, start_flag=True, hold=hold)
    assert observed[-1] == hold


def test_holding_the_flag_for_a_policy_without_it_is_refused() -> None:
    with pytest.raises(ValueError, match="flag"):
        observed_state(STATE, 1.0, start_flag=False, hold=1.0)


def test_a_held_flag_must_be_zero_or_one() -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        observed_state(STATE, 1.0, start_flag=True, hold=0.5)
