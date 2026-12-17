from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from vla_chess.sim.scene import DEFAULT_APPEARANCE, DEFAULT_BOARD_POSE, Appearance, Rgba

# Largest relative change any size knob may draw: past it a draw could shrink a size to nothing.
MAX_RELATIVE_SIZE_CHANGE: Final = 0.5


@dataclass(frozen=True)
class VariationKnobs:
    """How far each scene draws its board size, piece size and shades from the nominal scene.

    Attributes:
        square_pitch: Largest relative change of the square pitch, e.g. 0.05 for +-5 %.
        piece_scale: Largest relative change of the piece set's size.
        shade: Largest relative change of each surface's brightness.
        tint: Largest absolute change of each colour channel, on top of the brightness.
    """

    square_pitch: float = 0.0
    piece_scale: float = 0.0
    shade: float = 0.0
    tint: float = 0.0

    def __post_init__(self) -> None:
        """Reject a knob that is negative or could shrink a size to nothing.

        Raises:
            ValueError: If a knob is negative, or a size knob reaches `MAX_RELATIVE_SIZE_CHANGE`.
        """
        for name in ("square_pitch", "piece_scale", "shade", "tint"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")
        for name in ("square_pitch", "piece_scale"):
            if getattr(self, name) >= MAX_RELATIVE_SIZE_CHANGE:
                raise ValueError(
                    f"{name} must stay below {MAX_RELATIVE_SIZE_CHANGE}, got {getattr(self, name)}"
                )


@dataclass(frozen=True)
class SceneVariation:
    """One scene's draw: its square pitch, piece-set size and shades.

    Attributes:
        square_pitch: Distance between neighbouring square centres, metres.
        piece_scale: Size of the piece set relative to the nominal one.
        appearance: Shades of the board and pieces.
    """

    square_pitch: float
    piece_scale: float
    appearance: Appearance


def sample_variation(knobs: VariationKnobs, rng: np.random.Generator) -> SceneVariation:
    """Draw one scene's sizes and shades, each uniformly inside its knob's range.

    Every surface draws its own brightness and tint, so the light and dark squares, the board's
    base and the two sides' pieces vary independently.

    Args:
        knobs: How far each property may stray from the nominal scene.
        rng: Source of the draws. The same generator state always draws the same scene.

    Returns:
        The drawn variation; the nominal scene when every knob is zero.
    """
    pitch = DEFAULT_BOARD_POSE.square_pitch * (1.0 + rng.uniform(-1.0, 1.0) * knobs.square_pitch)
    scale = 1.0 + rng.uniform(-1.0, 1.0) * knobs.piece_scale
    nominal = DEFAULT_APPEARANCE
    appearance = Appearance(
        light_square_rgba=_shade(nominal.light_square_rgba, knobs, rng),
        dark_square_rgba=_shade(nominal.dark_square_rgba, knobs, rng),
        board_base_rgba=_shade(nominal.board_base_rgba, knobs, rng),
        white_piece_rgba=_shade(nominal.white_piece_rgba, knobs, rng),
        black_piece_rgba=_shade(nominal.black_piece_rgba, knobs, rng),
    )
    return SceneVariation(square_pitch=pitch, piece_scale=scale, appearance=appearance)


def _shade(rgba: Rgba, knobs: VariationKnobs, rng: np.random.Generator) -> Rgba:
    """Scale a colour's brightness and tint each channel, clipped to [0, 1], keeping it opaque."""
    brightness = 1.0 + rng.uniform(-1.0, 1.0) * knobs.shade
    tint = rng.uniform(-1.0, 1.0, size=3) * knobs.tint
    r, g, b = (float(v) for v in np.clip(np.asarray(rgba[:3]) * brightness + tint, 0.0, 1.0))
    return (r, g, b, 1.0)
