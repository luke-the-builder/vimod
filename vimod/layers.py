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
        **block_kwargs: Passed to every block. A list of length depth is unrolled, block i receives element i. Any other value, tuples included, is shared by all blocks.
    """
    def __init__(
        self,
        block: type[nn.Module],
        depth: int,
        **block_kwargs,
    ) -> None:
        super().__init__()
        assert isinstance(depth, int) and depth >= 1
        for key, value in block_kwargs.items():
            if isinstance(value, list):
                assert len(value) == depth, (
                    f"Stack: '{key}' is a list of length {len(value)}, expected {depth}. "
                    f"Pass a non-list value to share it, or wrap a literal list as [value] * depth."
                )
        self.depth = depth
        self.layers = nn.ModuleList(
            block(**{k: (v[i] if isinstance(v, list) else v) for k, v in block_kwargs.items()})
            for i in range(depth)
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, **kwargs)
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
        self.weight = nn.Parameter(torch.full((dim,), float(init_value), device=device, dtype=dtype))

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
        self.weight = nn.Parameter(torch.full((), float(init_value), device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight

    def no_weight_decay(self) -> set[str]:
        return {"weight"}


class PatchDropout(nn.Module):
    """
    Args:
        prob: Fraction of spatial tokens dropped per sample during training.
        num_prefix: Number of leading tokens always kept.
    """

    def __init__(self, prob: float = 0.5, num_prefix: int = 0) -> None:
        super().__init__()
        assert 0.0 <= prob < 1.0 and num_prefix >= 0
        self.prob = prob
        self.num_prefix = num_prefix

    def forward(self, x: torch.Tensor, return_indices: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        assert x.ndim == 3 and x.shape[1] > self.num_prefix
        if not self.training or self.prob == 0.0:
            return (x, None) if return_indices else x
        prefix, x = x[:, : self.num_prefix], x[:, self.num_prefix:]
        b, n, _ = x.shape
        num_keep = max(1, int(n * (1.0 - self.prob) + 0.5))
        indices = torch.rand(b, n, device=x.device).argsort(dim=-1)[:, :num_keep].sort(dim=-1).values
        x = x.gather(1, indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        x = torch.cat((prefix, x), dim=1) if self.num_prefix else x
        return (x, indices) if return_indices else x
