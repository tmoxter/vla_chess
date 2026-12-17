from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final

import numpy as np

from vla_chess.sim.scene import FILES, RANKS, PieceColor, PiecePlacement, PieceType

BACK_RANK: Sequence[PieceType] = (
    PieceType.ROOK,
    PieceType.KNIGHT,
    PieceType.BISHOP,
    PieceType.QUEEN,
    PieceType.KING,
    PieceType.BISHOP,
    PieceType.KNIGHT,
    PieceType.ROOK,
)

# Pieces other than the kings, drawn with these weights: pawns as often as everything else together.
NEIGHBOUR_TYPES: Final = (
    PieceType.PAWN,
    PieceType.KNIGHT,
    PieceType.BISHOP,
    PieceType.ROOK,
    PieceType.QUEEN,
)
NEIGHBOUR_TYPE_WEIGHTS: Final = (0.5, 0.125, 0.125, 0.125, 0.125)
BLACK_PAWN_START_RANK: Final = "7"


@dataclass(frozen=True)
class NeighbourKnobs:
    """How densely `random_board` fills the board around a move.

    Attributes:
        near_probability: Chance that each square touching the move's source or target, other
            than the squares the move passes through, holds a piece.
        far_max: Most pieces placed on the rest of the board; each layout draws its count
            uniformly from zero to this.
    """

    near_probability: float = 0.4
    far_max: int = 8


def single_pawn_position(
    square: str, color: PieceColor = PieceColor.BLACK
) -> tuple[PiecePlacement, ...]:
    """Build a board holding one pawn and nothing else.

    The bare board the "move the pawn one field forward" demonstrations are recorded on: with
    no other pieces to name against, the task is the push itself, not a coordinate.

    Args:
        square: Algebraic square the pawn stands on, e.g. "d7".
        color: The pawn's colour; black by default, matching the opening's back ranks.

    Returns:
        A one-element layout, ready to pass as the runner's `pieces`.
    """
    return (PiecePlacement(square, PieceType.PAWN, color),)


def pawns_position(
    squares: Sequence[str], color: PieceColor = PieceColor.BLACK
) -> tuple[PiecePlacement, ...]:
    """Build a board holding one pawn on each of the given squares and nothing else.

    Args:
        squares: Algebraic squares the pawns stand on, e.g. ["d7", "e7"].
        color: The pawns' colour; black by default, matching the opening's back ranks.

    Returns:
        One placement per square, in the order given, ready to pass as the runner's `pieces`.
    """
    return tuple(PiecePlacement(square, PieceType.PAWN, color) for square in squares)


def jitter_pieces(
    pieces: Sequence[PiecePlacement], radius: float, rng: np.random.Generator
) -> tuple[PiecePlacement, ...]:
    """Move every piece off its square centre by an independent draw inside a disk.

    Args:
        pieces: The board layout to jitter; squares, types and colours are kept.
        radius: Largest distance a piece is moved from its square centre, metres. Zero returns
            the layout unchanged.
        rng: Source of the draws, one offset per piece in layout order.

    Returns:
        The layout with each placement's offset drawn uniformly over the disk.

    Raises:
        ValueError: If the radius is negative.
    """
    if radius < 0.0:
        raise ValueError(f"jitter radius must be non-negative, got {radius}")
    if radius == 0.0:
        return tuple(pieces)
    jittered = []
    for piece in pieces:
        distance = radius * float(np.sqrt(rng.uniform()))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        offset = (distance * float(np.cos(angle)), distance * float(np.sin(angle)))
        jittered.append(replace(piece, offset=offset))
    return tuple(jittered)


def placement_on(pieces: Sequence[PiecePlacement], square: str) -> PiecePlacement:
    """Find the piece standing on a square.

    Args:
        pieces: The board layout to search.
        square: Algebraic square name, e.g. "d7".

    Returns:
        The placement on that square.

    Raises:
        ValueError: If no piece stands on the square.
    """
    for piece in pieces:
        if piece.square == square:
            return piece
    raise ValueError(f"no piece on {square}")


def starting_position() -> tuple[PiecePlacement, ...]:
    """Build the initial chess position.

    Returns:
        The 32 placements of the opening position, black on ranks 7 and 8 and white on
        ranks 1 and 2, ordered file by file.
    """
    placements = []
    for index, file in enumerate(FILES):
        placements.append(PiecePlacement(f"{file}8", BACK_RANK[index], PieceColor.BLACK))
        placements.append(PiecePlacement(f"{file}7", PieceType.PAWN, PieceColor.BLACK))
        placements.append(PiecePlacement(f"{file}1", BACK_RANK[index], PieceColor.WHITE))
        placements.append(PiecePlacement(f"{file}2", PieceType.PAWN, PieceColor.WHITE))
    return tuple(placements)


def _squares_around(square: str) -> set[str]:
    """List the squares that touch a square, diagonals included."""
    file, rank = FILES.index(square[0]), RANKS.index(square[1])
    return {
        f"{FILES[f]}{RANKS[r]}"
        for f in range(file - 1, file + 2)
        for r in range(rank - 1, rank + 2)
        if 0 <= f < len(FILES) and 0 <= r < len(RANKS) and (f, r) != (file, rank)
    }


def _path_squares(source: str, target: str) -> set[str]:
    """List the squares a black pawn's move passes through, its target included.

    Args:
        source: Square the pawn stands on.
        target: Square it moves to: one rank down on its own or a neighbouring file, or two
            ranks down its own file from rank 7.

    Returns:
        The target, plus the square it crosses on a two-square push.

    Raises:
        ValueError: If no black pawn can move from `source` to `target`.
    """
    files = FILES.index(target[0]) - FILES.index(source[0])
    ranks = int(target[1]) - int(source[1])
    if ranks == -1 and abs(files) <= 1:
        return {target}
    if ranks == -2 and files == 0 and source[1] == BLACK_PAWN_START_RANK:
        return {f"{source[0]}{int(source[1]) - 1}", target}
    raise ValueError(f"no black pawn moves from {source} to {target}")


def _draw_piece(square: str, rng: np.random.Generator) -> PiecePlacement:
    """Draw a non-king piece of either colour for a square, never a pawn on a back rank."""
    weights = np.array(NEIGHBOUR_TYPE_WEIGHTS)
    if square[1] in (RANKS[0], RANKS[-1]):
        weights[NEIGHBOUR_TYPES.index(PieceType.PAWN)] = 0.0
    piece_type = NEIGHBOUR_TYPES[int(rng.choice(len(NEIGHBOUR_TYPES), p=weights / weights.sum()))]
    color = PieceColor.WHITE if rng.uniform() < 0.5 else PieceColor.BLACK
    return PiecePlacement(square, piece_type, color)


def random_board(
    source: str, target: str, knobs: NeighbourKnobs, rng: np.random.Generator
) -> tuple[PiecePlacement, ...]:
    """Lay out a board around a black pawn move, with the squares it moves through empty.

    The pawn stands on `source`. Each square touching the source or the target, other than the
    squares the move passes through, holds a piece with probability `knobs.near_probability`; one
    king of each colour stands somewhere on the rest of the board, and up to `knobs.far_max`
    further pieces fill it. Whether the position could arise in a game is not considered. Pieces
    stand on their square centres.

    Args:
        source: Square of the black pawn to push, e.g. "d7".
        target: Square the pawn moves to: one square forward, two forward from rank 7, or
            one diagonally forward, e.g. "d6", "d5" or "e6". The square ahead of a diagonal
            move may hold a piece.
        knobs: How densely the board is filled.
        rng: Source of every draw, so a layout is reproducible from it.

    Returns:
        The layout, the pawn on `source` first.

    Raises:
        ValueError: If a knob is out of range, or no black pawn can move from `source` to
            `target`.
    """
    if not 0.0 <= knobs.near_probability <= 1.0:
        raise ValueError(f"near_probability must lie in [0, 1], got {knobs.near_probability}")
    if knobs.far_max < 0:
        raise ValueError(f"far_max must be non-negative, got {knobs.far_max}")
    reserved = {source} | _path_squares(source, target)
    near = sorted((_squares_around(source) | _squares_around(target)) - reserved)
    pieces = [PiecePlacement(source, PieceType.PAWN, PieceColor.BLACK)]
    pieces += [_draw_piece(s, rng) for s in near if rng.uniform() < knobs.near_probability]
    free = sorted({f + r for f in FILES for r in RANKS} - reserved - {p.square for p in pieces})
    count = 2 + int(rng.integers(0, knobs.far_max + 1))
    chosen = [free[int(i)] for i in rng.choice(len(free), size=count, replace=False)]
    pieces.append(PiecePlacement(chosen[0], PieceType.KING, PieceColor.BLACK))
    pieces.append(PiecePlacement(chosen[1], PieceType.KING, PieceColor.WHITE))
    pieces += [_draw_piece(s, rng) for s in chosen[2:]]
    return tuple(pieces)
