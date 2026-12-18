"""Training samples streamed from a spool of episodes that generators keep writing.

Generators write finished episodes into a spool directory as captures (`dataset.capture`), each
under `ep-<index>`, and keep it bounded by evicting their own oldest ones. A reader turns the spool
into an endless stream of training samples in the shape an offline LeRobot dataset gives them:
one frame's images and state, the chunk of actions from that frame on, and the move's task. It
reads every capture once, newest first, before it reuses any, so the stream is as fresh as the
generators can keep it and reuses old episodes only while they fall behind.
"""

from __future__ import annotations

import re
import shutil
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import numpy as np

from vla_chess.dataset.capture import load_capture
from vla_chess.dataset.episode import Episode

# A finished capture's directory name; one still being written carries a `.tmp` suffix.
CAPTURE_NAME: Final = re.compile(r"ep-(\d+)")

# One training sample: arrays keyed by LeRobot feature name, plus the task string and indices.
Sample = dict[str, object]


def complete_captures(root: Path) -> list[tuple[int, Path]]:
    """List the finished captures in a spool.

    Args:
        root: The spool directory.

    Returns:
        (index, directory) of every finished capture, in index order.
    """
    found = []
    for path in root.iterdir():
        match = CAPTURE_NAME.fullmatch(path.name)
        if match is not None and path.is_dir():
            found.append((int(match.group(1)), path))
    return sorted(found)


def evict_oldest(root: Path, keep: int, shard: tuple[int, int] = (0, 1)) -> list[Path]:
    """Delete one shard's oldest captures, keeping its newest few.

    A shard owns the captures whose index is `i` mod `n`, so writers that evict only their own
    shard never delete the same capture.

    Args:
        root: The spool directory.
        keep: How many of the shard's newest captures to keep.
        shard: `(i, n)`, the shard whose captures are evicted.

    Returns:
        The deleted capture directories.

    Raises:
        ValueError: If `keep` is below one.
    """
    if keep < 1:
        raise ValueError(f"keep must be at least 1, got {keep}")
    owned = [path for index, path in complete_captures(root) if index % shard[1] == shard[0]]
    removed = owned[: max(len(owned) - keep, 0)]
    for path in removed:
        shutil.rmtree(path)
    return removed


def cut_sample(episode: Episode, frame: int, chunk: int, episode_index: int) -> Sample:
    """Cut one training sample out of an episode.

    Args:
        episode: The episode.
        frame: Index of the frame the sample observes.
        chunk: Number of actions the sample carries, from the observed frame's on.
        episode_index: Index the sample reports its episode under.

    Returns:
        The frame's camera images under `observation.images.<camera>` (uint8, height x width x
        channels, as rendered), its state under `observation.state`, the action chunk under
        `action` (chunk x action width; past the episode's end the last action repeats), which
        chunk entries lie past the end under `action_is_pad`, and `timestamp`, `frame_index`,
        `episode_index` and `task`.

    Raises:
        IndexError: If the frame lies outside the episode.
    """
    frames = episode.frames
    if not 0 <= frame < len(frames):
        raise IndexError(f"frame {frame} is outside an episode of {len(frames)} frames")
    steps = np.arange(frame, frame + chunk)
    clamped = np.minimum(steps, len(frames) - 1)
    observed = frames[frame]
    sample: Sample = {
        f"observation.images.{name}": image for name, image in observed.images.items()
    }
    sample["observation.state"] = np.asarray(observed.state, dtype=np.float32)
    sample["action"] = np.stack([frames[i].action for i in clamped]).astype(np.float32)
    sample["action_is_pad"] = steps >= len(frames)
    sample["timestamp"] = float(observed.timestamp)
    sample["frame_index"] = int(observed.frame_index)
    sample["episode_index"] = episode_index
    sample["task"] = episode.instruction
    return sample


def _unlabelled(episode: Episode) -> Episode:
    """Return the episode as it was captured."""
    return episode


class EpisodeStream:
    """An endless stream of training samples read from a spool.

    Each load takes the newest capture of this reader's partition that it has not read yet, or,
    once it has read them all, one of them at random. A load contributes a few random frames to a
    shuffle buffer, and the stream yields a random sample out of the buffer once it is full, so
    consecutive samples come from different episodes.
    """

    def __init__(
        self,
        root: Path,
        *,
        chunk: int,
        samples_per_episode: int,
        shuffle_buffer: int,
        rng: np.random.Generator,
        label: Callable[[Episode], Episode] = _unlabelled,
        partition: tuple[int, int] = (0, 1),
        poll_seconds: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Bind the stream to a spool.

        Args:
            root: The spool directory.
            chunk: Actions per sample, from the observed frame's on.
            samples_per_episode: Frames drawn from each load, without repeats; an episode with
                fewer frames gives all of them.
            shuffle_buffer: Samples held back and yielded in random order.
            rng: Source of every random choice the stream makes.
            label: Applied to each episode as it is loaded, e.g. to append the done label.
            partition: `(i, n)`: read only the captures whose index is `i` mod `n`, so `n`
                readers of one spool split it between them.
            poll_seconds: How long to wait before looking again when the partition is empty.
            sleep: Waits the given number of seconds.

        Raises:
            ValueError: If a count is below one or the partition is not one of `n`.
        """
        if min(chunk, samples_per_episode, shuffle_buffer) < 1:
            raise ValueError(
                "chunk, samples_per_episode and shuffle_buffer must be at least 1, got "
                f"{chunk}, {samples_per_episode}, {shuffle_buffer}"
            )
        if not 0 <= partition[0] < partition[1]:
            raise ValueError(f"partition {partition} is not one of {partition[1]}")
        self._root = root
        self._chunk = chunk
        self._samples_per_episode = samples_per_episode
        self._shuffle_buffer = shuffle_buffer
        self._rng = rng
        self._label = label
        self._partition = partition
        self._poll_seconds = poll_seconds
        self._sleep = sleep
        self._read: set[int] = set()
        self.fresh_loads = 0
        self.reused_loads = 0

    def __iter__(self) -> Iterator[Sample]:
        """Yield samples for as long as the caller keeps asking."""
        buffer: list[Sample] = []
        while True:
            while len(buffer) < self._shuffle_buffer:
                buffer.extend(self._load())
            pick = int(self._rng.integers(len(buffer)))
            buffer[pick], buffer[-1] = buffer[-1], buffer[pick]
            yield buffer.pop()

    def _load(self) -> list[Sample]:
        """Read one capture, waiting for the spool when it holds none, and cut its samples.

        Returns:
            The samples drawn from the capture, in random frame order.
        """
        while True:
            captures = [
                (index, path)
                for index, path in complete_captures(self._root)
                if index % self._partition[1] == self._partition[0]
            ]
            if not captures:
                self._sleep(self._poll_seconds)
                continue
            unread = [(index, path) for index, path in captures if index not in self._read]
            if unread:
                index, path = unread[-1]
            else:
                index, path = captures[int(self._rng.integers(len(captures)))]
            try:
                episode = self._label(load_capture(path))
            except FileNotFoundError:
                # Its generator evicted the capture between listing and loading.
                continue
            if index in self._read:
                self.reused_loads += 1
            else:
                self._read.add(index)
                self.fresh_loads += 1
            count = min(self._samples_per_episode, len(episode.frames))
            frames = self._rng.choice(len(episode.frames), size=count, replace=False)
            return [cut_sample(episode, int(f), self._chunk, index) for f in frames]
