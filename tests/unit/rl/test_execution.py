from collections import deque
from dataclasses import dataclass, field
from typing import Any

import pytest

from vla_chess.rl.execution import ChunkSchedule


@dataclass
class _Config:
    chunk_size: int = 50
    n_action_steps: int = 50


@dataclass
class _FakePolicy:
    """Mimics SmolVLA's action queue: an empty queue is refilled with a chunk's leading actions."""

    config: _Config = field(default_factory=_Config)
    chunks: int = 0
    noises: list[Any] = field(default_factory=list)
    _queues: dict[str, deque[int]] = field(default_factory=dict)

    def reset(self) -> None:
        self._queues = {"action": deque(maxlen=self.config.n_action_steps)}

    def select_action(self, batch: Any, noise: Any = None) -> int:
        if not self._queues["action"]:
            self.chunks += 1
            self.noises.append(noise)
            chunk = [self.chunks * 1000 + i for i in range(self.config.chunk_size)]
            self._queues["action"].extend(chunk[: self.config.n_action_steps])
        return self._queues["action"].popleft()


def _run(schedule: ChunkSchedule, steps: int) -> list[int]:
    schedule.reset()
    return [schedule.select_action({}) for _ in range(steps)]


def test_first_chunk_runs_its_own_length_then_the_regular_one() -> None:
    policy = _FakePolicy()
    actions = _run(ChunkSchedule(policy, steps=10, first_steps=50), 70)
    assert actions[:50] == [1000 + i for i in range(50)]
    assert actions[50:60] == [2000 + i for i in range(10)]
    assert actions[60:70] == [3000 + i for i in range(10)]


def test_reset_starts_a_new_first_chunk() -> None:
    policy = _FakePolicy()
    schedule = ChunkSchedule(policy, steps=10, first_steps=25)
    _run(schedule, 40)
    actions = _run(schedule, 30)
    assert actions[:25] == [4000 + i for i in range(25)]
    assert actions[25:30] == [5000 + i for i in range(5)]


def test_equal_lengths_execute_every_chunk_alike() -> None:
    policy = _FakePolicy()
    actions = _run(ChunkSchedule(policy, steps=25, first_steps=25), 75)
    assert [a // 1000 for a in actions] == [1] * 25 + [2] * 25 + [3] * 25


def test_noise_factory_feeds_every_chunk() -> None:
    policy = _FakePolicy()
    _run(ChunkSchedule(policy, steps=10, first_steps=50, noise=lambda: "zeros"), 70)
    assert policy.noises == ["zeros", "zeros", "zeros"]


def test_without_a_noise_factory_the_policy_samples_its_own() -> None:
    policy = _FakePolicy()
    _run(ChunkSchedule(policy, steps=10, first_steps=10), 20)
    assert policy.noises == [None, None]


@pytest.mark.parametrize(("steps", "first_steps"), [(0, 10), (10, 0), (51, 10), (10, 51)])
def test_lengths_outside_the_chunk_are_rejected(steps: int, first_steps: int) -> None:
    with pytest.raises(ValueError):
        ChunkSchedule(_FakePolicy(), steps=steps, first_steps=first_steps)
