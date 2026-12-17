import numpy as np
import pytest

from vla_chess.sim.positions import (
    NeighbourKnobs,
    jitter_pieces,
    pawns_position,
    placement_on,
    random_board,
    single_pawn_position,
    starting_position,
)
from vla_chess.sim.scene import PieceColor, PieceType


def test_starting_position_has_all_thirty_two_pieces() -> None:
    assert len(starting_position()) == 32


def test_single_pawn_position_is_one_black_pawn_on_the_named_square() -> None:
    (placement,) = single_pawn_position("d7")
    assert placement.square == "d7"
    assert placement.piece_type is PieceType.PAWN
    assert placement.color is PieceColor.BLACK


def test_single_pawn_position_honours_the_colour_argument() -> None:
    (placement,) = single_pawn_position("e2", PieceColor.WHITE)
    assert placement.color is PieceColor.WHITE


def test_pawns_position_stands_one_black_pawn_on_each_square_in_order() -> None:
    placements = pawns_position(["d7", "e7"])
    assert [p.square for p in placements] == ["d7", "e7"]
    assert all(p.piece_type is PieceType.PAWN for p in placements)
    assert all(p.color is PieceColor.BLACK for p in placements)


def test_jitter_pieces_keeps_every_piece_on_its_square_within_the_radius() -> None:
    pieces = pawns_position(["d7", "e7", "c6"])
    jittered = jitter_pieces(pieces, 0.008, np.random.default_rng(3))
    assert [(p.square, p.piece_type, p.color) for p in jittered] == [
        (p.square, p.piece_type, p.color) for p in pieces
    ]
    assert all(0.0 < np.hypot(*p.offset) <= 0.008 for p in jittered)
    assert len({p.offset for p in jittered}) == 3


def test_jitter_pieces_is_reproducible_from_its_generator() -> None:
    pieces = pawns_position(["d7"])
    first = jitter_pieces(pieces, 0.008, np.random.default_rng(11))
    second = jitter_pieces(pieces, 0.008, np.random.default_rng(11))
    assert first == second


def test_jitter_pieces_with_zero_radius_leaves_every_piece_centred() -> None:
    pieces = pawns_position(["d7", "e7"])
    assert jitter_pieces(pieces, 0.0, np.random.default_rng(0)) == pieces


def test_jitter_pieces_rejects_a_negative_radius() -> None:
    with pytest.raises(ValueError, match="radius"):
        jitter_pieces(pawns_position(["d7"]), -0.001, np.random.default_rng(0))


def test_placement_on_finds_the_piece_standing_on_a_square() -> None:
    pieces = jitter_pieces(pawns_position(["d7", "e7"]), 0.008, np.random.default_rng(5))
    assert placement_on(pieces, "e7") is pieces[1]


def test_placement_on_rejects_an_empty_square() -> None:
    with pytest.raises(ValueError, match="c6"):
        placement_on(pawns_position(["d7"]), "c6")


@pytest.mark.parametrize("seed", range(20))
def test_random_board_never_puts_a_pawn_on_a_back_rank(seed: int) -> None:
    pieces = random_board(
        "d7", "d6", NeighbourKnobs(near_probability=1.0), np.random.default_rng(seed)
    )
    assert all(p.square[1] not in "18" for p in pieces if p.piece_type is PieceType.PAWN)


def test_random_board_stands_a_black_pawn_on_the_source_and_leaves_the_target_empty() -> None:
    pieces = random_board("d7", "d5", NeighbourKnobs(), np.random.default_rng(3))
    pawn = placement_on(pieces, "d7")
    assert (pawn.piece_type, pawn.color) == (PieceType.PAWN, PieceColor.BLACK)
    assert {"d6", "d5"}.isdisjoint(p.square for p in pieces)


@pytest.mark.parametrize("target", ["c6", "e6"])
def test_random_board_leaves_a_diagonal_target_empty(target: str) -> None:
    knobs = NeighbourKnobs(near_probability=1.0, far_max=8)
    for seed in range(10):
        pieces = random_board("d7", target, knobs, np.random.default_rng(seed))
        assert target not in {p.square for p in pieces}


def test_random_board_may_block_the_square_ahead_of_a_diagonal_move() -> None:
    knobs = NeighbourKnobs(near_probability=1.0, far_max=0)
    pieces = random_board("d7", "e6", knobs, np.random.default_rng(4))
    assert "d6" in {p.square for p in pieces}


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("d7", "d8"),  # backwards
        ("d7", "f6"),  # two files across
        ("d7", "c5"),  # a diagonal two ranks deep
        ("d6", "d4"),  # a two-square push off the starting rank
        ("d7", "d4"),  # three squares
        ("d7", "e7"),  # sideways
    ],
)
def test_random_board_rejects_a_move_no_black_pawn_can_make(source: str, target: str) -> None:
    with pytest.raises(ValueError, match=f"{source}.*{target}"):
        random_board(source, target, NeighbourKnobs(), np.random.default_rng(0))


def test_random_board_puts_one_king_of_each_colour_on_the_board() -> None:
    pieces = random_board("d7", "d6", NeighbourKnobs(), np.random.default_rng(5))
    kings = sorted(p.color.value for p in pieces if p.piece_type is PieceType.KING)
    assert kings == sorted([PieceColor.BLACK.value, PieceColor.WHITE.value])


def test_random_board_places_no_square_twice() -> None:
    pieces = random_board("d7", "d6", NeighbourKnobs(), np.random.default_rng(11))
    squares = [p.square for p in pieces]
    assert len(squares) == len(set(squares))


def test_random_board_without_neighbours_holds_only_the_pawn_and_the_kings() -> None:
    knobs = NeighbourKnobs(near_probability=0.0, far_max=0)
    pieces = random_board("d7", "d6", knobs, np.random.default_rng(0))
    assert len(pieces) == 3


def test_random_board_with_certain_neighbours_fills_every_square_around_the_move() -> None:
    knobs = NeighbourKnobs(near_probability=1.0, far_max=0)
    pieces = random_board("d7", "d6", knobs, np.random.default_rng(2))
    around = {"c8", "d8", "e8", "c7", "e7", "c6", "e6", "c5", "d5", "e5"}
    assert around <= {p.square for p in pieces}


def test_random_board_is_reproducible_from_its_generator() -> None:
    first = random_board("e7", "e6", NeighbourKnobs(), np.random.default_rng(9))
    again = random_board("e7", "e6", NeighbourKnobs(), np.random.default_rng(9))
    assert first == again


def test_random_board_varies_with_the_generator() -> None:
    boards = {
        random_board("d7", "d6", NeighbourKnobs(), np.random.default_rng(s)) for s in range(5)
    }
    assert len(boards) == 5


@pytest.mark.parametrize(
    "knobs",
    [
        NeighbourKnobs(near_probability=-0.1),
        NeighbourKnobs(near_probability=1.5),
        NeighbourKnobs(far_max=-1),
    ],
)
def test_random_board_rejects_impossible_knobs(knobs: NeighbourKnobs) -> None:
    with pytest.raises(ValueError):
        random_board("d7", "d6", knobs, np.random.default_rng(0))
