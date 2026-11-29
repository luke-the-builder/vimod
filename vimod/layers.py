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