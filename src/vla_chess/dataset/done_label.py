"""The done label: an action entry that says the move is finished.

A policy has to end a move itself, from what it sees, rather than leave the controller to guess
the end from the arm coming to a stop. Demonstrations end with the arm holding still at the
move's last pose (`Phase.HOLD`); the label is 1 on those frames and 0 everywhere before them, and
the policy predicts it with the rest of its action chunk.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import numpy.typing as npt

from vla_chess.control.planner import Phase
from vla_chess.dataset.episode import Episode
from vla_chess.dataset.observe import STATE_FEATURE_NAMES, Frame


def done_labels(frames: Sequence[Frame]) -> npt.NDArray[np.float64]:
    """Label every frame of one recorded move as finished or not.

    Args:
        frames: The move's frames in order.

    Returns:
        1.0 for each frame of the final hold, 0.0 for every other frame.
    """
    return np.array([1.0 if f.phase is Phase.HOLD else 0.0 for f in frames], dtype=np.float64)


def with_done_label(episode: Episode) -> Episode:
    """Append the done label to every frame's action.

    Args:
        episode: The recorded move, ending in its final hold.

    Returns:
        The same episode with each frame's action one entry longer, the label last. States and
        the underlying rollout are unchanged.

    Raises:
        ValueError: If an action already carries more than the arm joints and the jaw, the
            episode has no final hold, or the hold is followed by anything else.
    """
    width = len(STATE_FEATURE_NAMES)
    if any(frame.action.shape != (width,) for frame in episode.frames):
        raise ValueError(f"the done label goes on {width}-wide actions only")
    labels = done_labels(episode.frames)
    if not labels.any():
        raise ValueError("the episode has no final hold to label as done")
    first = int(np.argmax(labels))
    if not labels[first:].all():
        raise ValueError("the hold has to be the end of the episode")
    frames = [
        replace(frame, action=np.append(frame.action, label))
        for frame, label in zip(episode.frames, labels, strict=True)
    ]
    return replace(episode, frames=frames)
