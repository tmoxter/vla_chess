import draccus
import pytest
import torch
from lerobot.configs.train import TrainPipelineConfig
from lerobot.optim.schedulers import LRSchedulerConfig

from vla_chess.train.lerobot_scheduler import SCHEDULER_TYPE, WarmupStableDecaySchedulerConfig

CONFIG = WarmupStableDecaySchedulerConfig(
    peak_lr=1e-4, num_warmup_steps=2, num_stable_steps=3, num_decay_steps=4, decay_lr=1e-5
)


def _rates(
    config: WarmupStableDecaySchedulerConfig, training_steps: int, count: int
) -> list[float]:
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=config.peak_lr)
    scheduler = config.build(optimizer, training_steps)
    rates = []
    for _ in range(count):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return rates


def test_the_schedule_is_registered_with_lerobot() -> None:
    assert LRSchedulerConfig.get_choice_class(SCHEDULER_TYPE) is WarmupStableDecaySchedulerConfig
    assert CONFIG.type == SCHEDULER_TYPE


def test_the_rates_follow_the_schedule() -> None:
    rates = _rates(CONFIG, training_steps=20, count=12)
    assert rates[:2] == pytest.approx([1e-4 / 3, 2e-4 / 3])
    assert rates[2:5] == pytest.approx([1e-4] * 3)
    assert rates[9:] == pytest.approx([1e-5] * 3)


def test_the_length_of_the_run_does_not_rescale_the_schedule() -> None:
    assert _rates(CONFIG, training_steps=5, count=12) == _rates(CONFIG, 100_000, 12)


def test_the_floor_must_not_exceed_the_peak() -> None:
    with pytest.raises(ValueError):
        WarmupStableDecaySchedulerConfig(
            peak_lr=1e-5, num_warmup_steps=0, num_stable_steps=0, num_decay_steps=1, decay_lr=1e-4
        )


def test_the_training_command_line_selects_the_schedule() -> None:
    cfg = draccus.parse(
        TrainPipelineConfig,
        args=[
            "--dataset.repo_id=local/x",
            f"--scheduler.type={SCHEDULER_TYPE}",
            "--scheduler.peak_lr=1e-4",
            "--scheduler.num_warmup_steps=500",
            "--scheduler.num_stable_steps=9500",
            "--scheduler.num_decay_steps=0",
            "--scheduler.decay_lr=2.5e-6",
        ],
    )
    assert cfg.scheduler == WarmupStableDecaySchedulerConfig(
        peak_lr=1e-4,
        num_warmup_steps=500,
        num_stable_steps=9500,
        num_decay_steps=0,
        decay_lr=2.5e-6,
    )


def test_an_optimizer_at_another_rate_is_rejected() -> None:
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=3e-4)
    with pytest.raises(ValueError):
        CONFIG.build(optimizer, 100)
