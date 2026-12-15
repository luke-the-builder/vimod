import torch
from torch import nn


def weight_decay_groups(model: nn.Module, weight_decay: float = 0.05) -> list[dict]:
    """
    Args:
        model: Model whose parameters are grouped.
        weight_decay: Decay rate for the decay group.
    """
    assert weight_decay >= 0
    by_id: dict[int, tuple[nn.Parameter, list[str]]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        by_id.setdefault(id(param), (param, []))[1].append(name)
    known = {name for _, names in by_id.values() for name in names}
    skip: set[str] = set()
    for module_name, module in model.named_modules():
        hook = getattr(module, "no_weight_decay", None)
        if hook is not None:
            for name in hook():
                full = f"{module_name}.{name}" if module_name else name
                assert full in known, full
                skip.add(full)

    decay, no_decay = [], []
    for param, names in by_id.values():
        if not param.requires_grad:
            continue
        exempt = param.ndim <= 1 or any(name in skip for name in names)
        (no_decay if exempt else decay).append(param)
    assert decay or no_decay

    if weight_decay == 0:
        return [{"params": decay + no_decay, "weight_decay": 0.0}]
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


class Optimizer:
    """
    Args:
        model: Model whose trainable parameters are optimized.
        optimizer: torch.optim.Optimizer class.
        lr: Learning rate. None uses the optimizer's default.
        weight_decay: Decay rate for the decay group.
        **kwargs: Passed to the optimizer.
    """

    def __new__(
        cls,
        model: nn.Module,
        optimizer: type[torch.optim.Optimizer] = torch.optim.AdamW,
        lr: float | None = None,
        weight_decay: float = 0.05,
        **kwargs,
    ) -> torch.optim.Optimizer:
        assert lr is None or lr > 0
        groups = weight_decay_groups(model, weight_decay)
        if lr is not None:
            kwargs["lr"] = lr
        return optimizer(groups, **kwargs)
