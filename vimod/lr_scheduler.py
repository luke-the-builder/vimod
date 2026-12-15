import math
import torch
from torch.optim.lr_scheduler import LRScheduler


class _WarmupScheduler(LRScheduler):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        warmup_steps: int = 0,
        min_lr: float = 0.0,
        warmup_start_lr: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        assert total_steps >= 1 and 0 <= warmup_steps <= total_steps
        assert min_lr >= 0.0 and warmup_start_lr >= 0.0
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr
        super().__init__(optimizer, last_epoch)

    def decay_factor(self, progress: float) -> float:
        raise NotImplementedError

    def get_lr(self) -> list[float]:
        step = max(0, self.last_epoch)
        if step < self.warmup_steps:
            alpha = step / self.warmup_steps
            return [self.warmup_start_lr + (base_lr - self.warmup_start_lr) * alpha for base_lr in self.base_lrs]
        if self.total_steps == self.warmup_steps:
            return list(self.base_lrs)
        progress = min(1.0, (step - self.warmup_steps) / (self.total_steps - self.warmup_steps))
        decay = self.decay_factor(progress)
        return [self.min_lr + (base_lr - self.min_lr) * decay for base_lr in self.base_lrs]


class LinearScheduler(_WarmupScheduler):
    """
    Args:
        optimizer: Wrapped optimizer.
        total_steps: Total number of steps.
        warmup_steps: Number of linear warmup steps.
        min_lr: Final learning rate after decay.
        warmup_start_lr: Initial learning rate at step 0 when warming up.
        last_epoch: Index of the last step.
    """

    def decay_factor(self, progress: float) -> float:
        return 1.0 - progress


class CosineScheduler(_WarmupScheduler):
    """
    Args:
        optimizer: Wrapped optimizer.
        total_steps: Total number of steps.
        warmup_steps: Number of linear warmup steps.
        min_lr: Final learning rate after decay.
        warmup_start_lr: Initial learning rate at step 0 when warming up.
        last_epoch: Index of the last step.
    """

    def decay_factor(self, progress: float) -> float:
        return 0.5 * (1.0 + math.cos(math.pi * progress))
