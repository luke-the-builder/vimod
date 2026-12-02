import torch
from torch import nn


class MeanPoolHead(nn.Module):
    """
    Args:
        dim: Token dimension.
        num_classes: Number of output classes.
        norm_layer: Norm class applied to the pooled vector, or None.
        bias: Projection bias.
        num_prefix: Number of leading tokens excluded from the mean.
        device: Parameter device.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        dim: int,
        num_classes: int,
        norm_layer: type[nn.Module] | None = nn.LayerNorm,
        bias: bool = True,
        num_prefix: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_prefix = num_prefix
        factory = {"device": device, "dtype": dtype}
        self.norm = norm_layer(dim, **factory) if norm_layer else nn.Identity()
        self.proj = nn.Linear(dim, num_classes, bias=bias, **factory)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3 and x.shape[-1] == self.dim and x.shape[1] > self.num_prefix
        return self.proj(self.norm(x[:, self.num_prefix:].mean(dim=1)))


class ClsTokenHead(nn.Module):
    """
    Args:
        dim: Token dimension.
        num_classes: Number of output classes.
        norm_layer: Norm class applied to the class token, or None.
        bias: Projection bias.
        token_index: Index of the class token, negatives count from the end.
        device: Parameter device.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        dim: int,
        num_classes: int,
        norm_layer: type[nn.Module] | None = nn.LayerNorm,
        bias: bool = True,
        token_index: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.token_index = token_index
        factory = {"device": device, "dtype": dtype}
        self.norm = norm_layer(dim, **factory) if norm_layer else nn.Identity()
        self.proj = nn.Linear(dim, num_classes, bias=bias, **factory)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3 and x.shape[-1] == self.dim
        assert -x.shape[1] <= self.token_index < x.shape[1]
        return self.proj(self.norm(x[:, self.token_index]))
