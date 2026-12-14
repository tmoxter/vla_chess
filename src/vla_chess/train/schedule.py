import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Schedule:
    """A warmup-stable-decay learning-rate shape, as a multiplier on the peak rate.

    The rate rises linearly over the warmup, holds the peak through the stable phase, follows a
    half cosine down to the floor over the decay, and holds the floor from then on. The phases are
    fixed in steps and never rescaled to the length of a training run.

    Attributes:
        warmup_steps: Steps spent rising to the peak.
        stable_steps: Steps held at the peak after the warmup.
        decay_steps: Steps spent decaying from the peak to the floor; 0 keeps the peak forever.
        floor: Final rate as a fraction of the peak, in [0, 1].
    """

    warmup_steps: int
    stable_steps: int
    decay_steps: int
    floor: float

    def __post_init__(self) -> None:
        """Reject negative phase lengths and floors outside [0, 1].

        Raises:
            ValueError: If any phase length is negative or the floor lies outside [0, 1].
        """
        for name in ("warmup_steps", "stable_steps", "decay_steps"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")
        if not 0.0 <= self.floor <= 1.0:
            raise ValueError(f"floor must lie in [0, 1], got {self.floor}")

    @property
    def stable_from(self) -> int:
        """First step at the peak rate."""
        return self.warmup_steps

    @property
    def decay_from(self) -> int:
        """First step of the decay."""
        return self.warmup_steps + self.stable_steps

    @property
    def floor_from(self) -> int:
        """First step at the floor."""
        return self.decay_from + self.decay_steps

    def multiplier(self, step: int) -> float:
        """Give the learning rate at a step as a fraction of the peak.

        Args:
            step: Optimizer step, counted from 0.

        Returns:
            The rate divided by the peak rate.

        Raises:
            ValueError: If the step is negative.
        """
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")
        if step < self.warmup_steps:
            return (step + 1) / (self.warmup_steps + 1)
        if self.decay_steps == 0 or step < self.decay_from:
            return 1.0
        progress = min(step - self.decay_from, self.decay_steps) / self.decay_steps
        return self.floor + (1.0 - self.floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
