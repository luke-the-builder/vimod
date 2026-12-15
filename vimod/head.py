import torch
from torch import nn


class PoolHead(nn.Module):
    """
    Args:
        dim: Token dimension.
        num_classes: Number of output classes.
        norm_layer: Norm class applied to the pooled vector, or None.
        bias: Projection bias.
        num_prefix: Number of leading tokens excluded from pooling.
        pool: Pooling over spatial tokens: "mean", "max" or "gem".
        p: Initial generalized-mean exponent. 1 is mean pooling, larger values approach max pooling. Clamped to a positive floor in forward.
        eps: Numerical floor of the generalized mean, also the lower clamp for p.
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
        pool: str = "mean",
        p: float = 1.0,
        eps: float = 1e-6,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        assert pool in ("mean", "max", "gem") and p > 0.0 and eps > 0.0
        self.dim = dim
        self.num_prefix = num_prefix
        self.pool = pool
        self.eps = eps
        self.p = nn.Parameter(torch.tensor(float(p), device=device, dtype=dtype)) if pool == "gem" else None

        factory = {"device": device, "dtype": dtype}
        self.norm = norm_layer(dim, **factory) if norm_layer else nn.Identity()
        self.proj = nn.Linear(dim, num_classes, bias=bias, **factory)

    def pool_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if self.pool == "max":
            return x.amax(dim=1)
        if self.pool == "gem":
            p = self.p.clamp(min=self.eps)
            mag = x.abs().clamp(min=self.eps)
            peak = mag.amax(dim=1, keepdim=True)
            mean = (x.sign() * (mag / peak).pow(p)).mean(dim=1)
            return mean.sign() * mean.abs().clamp(min=self.eps).pow(1.0 / p) * peak.squeeze(1)
        return x.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3 and x.shape[-1] == self.dim and x.shape[1] > self.num_prefix
        return self.proj(self.norm(self.pool_tokens(x[:, self.num_prefix:])))

    def no_weight_decay(self) -> set[str]:
        return {"p"} if self.p is not None else set()


class MeanPoolHead(PoolHead):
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
        super().__init__(
            dim, num_classes, norm_layer=norm_layer, bias=bias, num_prefix=num_prefix,
            pool="mean", device=device, dtype=dtype,
        )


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
