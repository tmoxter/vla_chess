"""How much of each predicted action chunk a SmolVLA policy executes, and from which noise.

SmolVLA predicts a chunk of actions per query and keeps a queue of the leading ones it executes
before querying again. `ChunkSchedule` sets that queue length per chunk: the first chunk of a
rollout can run longer than the rest. It can also fix the initial noise every chunk is
integrated from, in place of the fresh Gaussian draw the policy takes by default.

This relies on the LeRobot 0.6.1 SmolVLA queue (`_queues["action"]`, refilled when empty with the
first `config.n_action_steps` actions of a new chunk, its length fixed at `reset`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sized
from typing import Protocol

ACTION_QUEUE = "action"


class ChunkConfig(Protocol):
    """The two chunk lengths of a SmolVLA config this wrapper reads and sets."""

    n_action_steps: int

    @property
    def chunk_size(self) -> int:
        """Actions predicted per chunk."""
        ...


class QueuedPolicy(Protocol):
    """The part of a SmolVLA policy this wrapper drives."""

    @property
    def config(self) -> ChunkConfig:
        """The policy's config."""
        ...

    @property
    def _queues(self) -> Mapping[str, Sized]:
        """The policy's queues of pending actions, keyed by `ACTION_QUEUE` among others."""
        ...

    def reset(self) -> None:
        """Empty the queues for a new rollout."""
        ...

    def select_action(self, batch: object, noise: object = None) -> object:
        """Return the next queued action, predicting a chunk when the queue is empty."""
        ...


class ChunkSchedule:
    """A policy wrapper that executes `first_steps` actions of a rollout's first chunk and `steps`
    of every later one."""

    def __init__(
        self,
        policy: QueuedPolicy,
        steps: int,
        first_steps: int,
        noise: Callable[[], object] | None = None,
    ) -> None:
        """Wrap a SmolVLA policy.

        Args:
            policy: The policy; its `config.n_action_steps` is set by this wrapper from here on.
            steps: Actions executed from each chunk after the first.
            first_steps: Actions executed from the first chunk after `reset`.
            noise: Returns the initial noise each chunk is integrated from; the policy draws
                its own Gaussian noise when None.

        Raises:
            ValueError: If either length is below one or above the policy's chunk size.
        """
        chunk = int(policy.config.chunk_size)
        for name, value in (("steps", steps), ("first_steps", first_steps)):
            if not 1 <= value <= chunk:
                raise ValueError(f"{name} must lie in [1, {chunk}], got {value}")
        self._policy = policy
        self._steps = steps
        self._first_steps = first_steps
        self._noise = noise
        self._first = True

    def reset(self) -> None:
        """Start a new rollout, whose first chunk runs for `first_steps` actions."""
        # The queue's capacity is fixed here, so it has to hold the longer of the two lengths.
        self._policy.config.n_action_steps = max(self._steps, self._first_steps)
        self._policy.reset()
        self._first = True

    def select_action(self, batch: object) -> object:
        """Return the next action, querying a new chunk when the executed part is used up.

        Args:
            batch: The preprocessed observation, as the policy's `select_action` takes it.

        Returns:
            The policy's next action.
        """
        if not self._policy._queues[ACTION_QUEUE]:
            self._policy.config.n_action_steps = self._first_steps if self._first else self._steps
            self._first = False
        if self._noise is None:
            return self._policy.select_action(batch)
        return self._policy.select_action(batch, noise=self._noise())
