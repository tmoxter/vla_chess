import math

import pytest

from vla_chess.train.schedule import Schedule


def test_warmup_rises_linearly_to_the_peak() -> None:
    schedule = Schedule(warmup_steps=4, stable_steps=0, decay_steps=0, floor=0.1)
    assert [schedule.multiplier(s) for s in range(5)] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])


def test_the_stable_phase_holds_the_peak() -> None:
    schedule = Schedule(warmup_steps=2, stable_steps=10, decay_steps=5, floor=0.1)
    assert all(schedule.multiplier(s) == 1.0 for s in range(2, 13))


def test_the_decay_follows_a_half_cosine_down_to_the_floor() -> None:
    schedule = Schedule(warmup_steps=0, stable_steps=0, decay_steps=10, floor=0.2)
    assert schedule.multiplier(0) == pytest.approx(1.0)
    assert schedule.multiplier(5) == pytest.approx(0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi / 2)))
    assert schedule.multiplier(10) == pytest.approx(0.2)


def test_the_floor_holds_after_the_decay_however_long_training_runs() -> None:
    schedule = Schedule(warmup_steps=1, stable_steps=2, decay_steps=3, floor=0.05)
    assert schedule.multiplier(6) == pytest.approx(0.05)
    assert schedule.multiplier(1_000_000) == pytest.approx(0.05)


def test_without_a_decay_the_rate_stays_at_the_peak() -> None:
    schedule = Schedule(warmup_steps=3, stable_steps=0, decay_steps=0, floor=0.0)
    assert schedule.multiplier(3) == 1.0
    assert schedule.multiplier(50_000) == 1.0


def test_the_end_of_each_phase_is_reported() -> None:
    schedule = Schedule(warmup_steps=500, stable_steps=9_500, decay_steps=2_000, floor=0.025)
    assert schedule.stable_from == 500
    assert schedule.decay_from == 10_000
    assert schedule.floor_from == 12_000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"warmup_steps": -1, "stable_steps": 0, "decay_steps": 0, "floor": 0.1},
        {"warmup_steps": 0, "stable_steps": -1, "decay_steps": 0, "floor": 0.1},
        {"warmup_steps": 0, "stable_steps": 0, "decay_steps": -1, "floor": 0.1},
        {"warmup_steps": 0, "stable_steps": 0, "decay_steps": 0, "floor": -0.1},
        {"warmup_steps": 0, "stable_steps": 0, "decay_steps": 0, "floor": 1.5},
    ],
)
def test_impossible_schedules_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Schedule(**kwargs)  # type: ignore[arg-type]


def test_a_negative_step_is_rejected() -> None:
    with pytest.raises(ValueError):
        Schedule(warmup_steps=1, stable_steps=1, decay_steps=1, floor=0.1).multiplier(-1)
