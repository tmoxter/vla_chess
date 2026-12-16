"""The move-start flag: a state entry that tells the beginning of a move from its end.

A move begins and ends with the arm still, often in the same pose, and on squares the jaws hide
at rest the image cannot tell the two apart either. The flag is on until the arm is first
commanded away from the pose the move began in, and off for the rest of the move, so a policy
reads "go" and "stay" off its state. It is read off the arm commands rather than the measured
joints, because the demonstrations shake the measured arm with action noise while it waits, and
the commands they record are the clean ones; a live rollout applies the same rule to the
commands its policy sends.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Final

import numpy as np
import numpy.typing as npt

from vla_chess.dataset.episode import Episode
from vla_chess.sim.scene import ARM_JOINT_NAMES

# How far any arm joint must be commanded from the start pose before the move counts as begun,
# radians. A demonstration's approach crosses it 0.4-0.7 s after setting off; a policy that
# stays put moves its commands less than this.
START_FLAG_THRESHOLD: Final = 0.05

# The command entries the flag reads: the arm joints, which lead every command vector.
_ARM_JOINTS: Final = len(ARM_JOINT_NAMES)


class MoveStartFlag:
    """Tracks one move's flag online, from the arm commands sent so far."""

    def __init__(self, start: Sequence[float], threshold: float = START_FLAG_THRESHOLD) -> None:
        """Begin a move at a pose.

        Args:
            start: The arm pose the move begins in, radians, in `ARM_JOINT_NAMES` order.
            threshold: Largest per-joint distance from `start`, radians, a command may hold
                while the flag stays on.

        Raises:
            ValueError: If the threshold is negative.
        """
        if threshold < 0.0:
            raise ValueError(f"threshold must be non-negative, got {threshold}")
        self._start = np.asarray(start, dtype=np.float64)[:_ARM_JOINTS]
        self._threshold = threshold
        self._begun = False

    @property
    def value(self) -> float:
        """The flag for the next observation: 1.0 before the move begins, 0.0 after."""
        return 0.0 if self._begun else 1.0

    def command(self, action: npt.ArrayLike) -> None:
        """Record one command sent to the arm.

        Args:
            action: The command, arm joints first in `ARM_JOINT_NAMES` order, radians; entries
                after the arm joints are ignored.
        """
        arm = np.asarray(action, dtype=np.float64)[:_ARM_JOINTS]
        if float(np.max(np.abs(arm - self._start))) > self._threshold:
            self._begun = True


def move_start_flags(
    actions: npt.ArrayLike, start: Sequence[float], threshold: float = START_FLAG_THRESHOLD
) -> npt.NDArray[np.float64]:
    """Compute the flag for every frame of one recorded move.

    Args:
        actions: The move's per-frame commands in order, one per row, arm joints first; row i
            is the command sent after frame i was observed.
        start: The arm pose the move begins in, radians.
        threshold: Largest per-joint distance from `start`, radians, a command may hold while
            the flag stays on.

    Returns:
        One flag per row: frame i's flag reflects the commands of frames before it.
    """
    flag = MoveStartFlag(start, threshold)
    flags = []
    for action in np.asarray(actions):
        flags.append(flag.value)
        flag.command(action)
    return np.array(flags, dtype=np.float64)


def with_start_flag(episode: Episode, threshold: float = START_FLAG_THRESHOLD) -> Episode:
    """Append the move-start flag to every frame's state.

    Args:
        episode: The recorded move; its frame actions are read in order, from the pose its
            spec begins in.
        threshold: Largest per-joint distance from the start pose, radians, a command may hold
            while the flag stays on.

    Returns:
        The same episode with each frame's state one entry longer, the flag last. Actions and the
        underlying rollout are unchanged.
    """
    flags = move_start_flags(
        [frame.action for frame in episode.frames], episode.spec.begin_qpos, threshold
    )
    frames = [
        replace(frame, state=np.append(frame.state, flag))
        for frame, flag in zip(episode.frames, flags, strict=True)
    ]
    return replace(episode, frames=frames)
