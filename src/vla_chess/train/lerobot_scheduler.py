import logging
import math
from dataclasses import dataclass

from lerobot.optim.schedulers import LRSchedulerConfig
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from vla_chess.train.schedule import Schedule

SCHEDULER_TYPE = "warmup_stable_decay"


@LRSchedulerConfig.register_subclass(SCHEDULER_TYPE)
@dataclass
class WarmupStableDecaySchedulerConfig(LRSchedulerConfig):  # type: ignore[misc]
    """lerobot scheduler config for a fixed warmup-stable-decay schedule.

    Every phase is given in steps and used as given, whatever the length of the run.

    Attributes:
        peak_lr: Learning rate held through the stable phase.
        num_warmup_steps: Steps spent rising to the peak.
        num_stable_steps: Steps held at the peak after the warmup.
        num_decay_steps: Steps of half-cosine decay to `decay_lr`; 0 keeps the peak forever.
        decay_lr: Learning rate held after the decay.
    """

    peak_lr: float = 1e-4
    num_warmup_steps: int = 0
    num_stable_steps: int = 0
    num_decay_steps: int = 0
    decay_lr: float = 0.0

    def __post_init__(self) -> None:
        """Validate the schedule as soon as it is configured.

        Raises:
            ValueError: If the peak is not positive, the floor exceeds it, or a phase is negative.
        """
        self.schedule()

    def schedule(self) -> Schedule:
        """Express the configured phases as a multiplier on the peak rate.

        Returns:
            The schedule shape.

        Raises:
            ValueError: If the peak is not positive, the floor exceeds it, or a phase is negative.
        """
        if self.peak_lr <= 0:
            raise ValueError(f"peak_lr must be positive, got {self.peak_lr}")
        return Schedule(
            warmup_steps=self.num_warmup_steps,
            stable_steps=self.num_stable_steps,
            decay_steps=self.num_decay_steps,
            floor=self.decay_lr / self.peak_lr,
        )

    def build(self, optimizer: Optimizer, num_training_steps: int) -> LambdaLR:
        """Build the per-step scheduler for an optimizer whose base rate is the peak.

        Args:
            optimizer: Optimizer whose learning rate the scheduler drives.
            num_training_steps: Length of the run; logged against the phases, never used to
                rescale them.

        Returns:
            A scheduler stepping the optimizer's rate along the schedule.

        Raises:
            ValueError: If the optimizer's base rate differs from the peak.
        """
        schedule = self.schedule()
        for group in optimizer.param_groups:
            if not math.isclose(group["lr"], self.peak_lr, rel_tol=1e-9):
                raise ValueError(
                    f"optimizer lr {group['lr']} differs from the schedule's peak {self.peak_lr}"
                )
        decay = (
            f"decay from step {schedule.decay_from} to {self.decay_lr:.2e} at {schedule.floor_from}"
            if self.num_decay_steps
            else "no decay"
        )
        logging.info(
            "LR schedule: peak %.2e from step %d, %s; run of %d steps",
            self.peak_lr,
            schedule.stable_from,
            decay,
            num_training_steps,
        )
        return LambdaLR(optimizer, schedule.multiplier)
