import torch
from torch import nn

class DropPath(nn.Module):
    """
    Args:
        drop_path: Per-sample drop probability.
    """

    def __init__(self, drop_path: float = 0.0) -> None:
        super().__init__()
        assert 0.0 <= drop_path < 1.0
        self.drop_path = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_path == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_path
        mask = torch.rand(x.shape[0], device=x.device) < keep
        return x * mask.to(x.dtype).view(-1, *([1] * (x.ndim - 1))) / keep


class Stack(nn.Module):
    """
    Args:
        block: Block class.
        depth: Number of blocks.
        **block_kwargs: Passed to every block.
    """

    def __init__(
        self,
        block: type[nn.Module],
        depth: int,
        **block_kwargs,
    ) -> None:
        super().__init__()
        assert isinstance(depth, int) and depth >= 1
        self.depth = depth
        self.layers = nn.ModuleList(block(**block_kwargs) for _ in range(depth))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class LayerScale(nn.Module):
    """
    Args:
        dim: Feature dimension.
        init_value: Initial scale, shared by every position, per channel.
        device: Parameter device.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        dim: int,
        init_value: float = 1e-5,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        assert dim >= 1
        self.dim = dim
        self.init_value = init_value
        self.weight = nn.Parameter(torch.empty(dim, device=device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.constant_(self.weight, self.init_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] == self.dim
        return x * self.weight

    def no_weight_decay(self) -> set[str]:
        return {"weight"}


class ReZero(nn.Module):
    """
    Args:
        init_value: Initial scale, shared by every position and channel.
        device: Parameter device.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        init_value: float = 0.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.init_value = init_value
        self.weight = nn.Parameter(torch.empty((), device=device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.constant_(self.weight, self.init_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight

    def no_weight_decay(self) -> set[str]:
        return {"weight"}
