import torch
from torch import nn


class LearnedAbsolutePosEmbed(nn.Module):
    """
    Args:
        dim: Token dimension.
        grid_size: Token grid side, or a (height, width) pair.
        num_prefix: Number of leading non-spatial tokens.
        init_std: Std of the truncated-normal init.
        device: Parameter device.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        dim: int,
        grid_size: int | tuple[int, int],
        num_prefix: int = 0,
        init_std: float = 0.02,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        gh, gw = grid_size
        assert init_std >= 0.0
        self.dim = dim
        self.num_tokens = gh * gw
        self.num_prefix = num_prefix
        weight = torch.empty(1, num_prefix + self.num_tokens, dim, device=device, dtype=dtype)
        if init_std == 0.0:
            nn.init.zeros_(weight)
        else:
            nn.init.trunc_normal_(weight, std=init_std)
        self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1:] == (self.num_prefix + self.num_tokens, self.dim)
        return x + self.weight

    def no_weight_decay(self) -> set[str]:
        return {"weight"}


class SinCosPosEmbed(nn.Module):
    """
    Args:
        dim: Token dimension, divisible by 4.
        grid_size: Token grid side, or a (height, width) pair.
        temperature: Base of the frequency ladder.
        num_prefix: Number of leading non-spatial tokens.
        device: Buffer device.
        dtype: Buffer dtype.
    """

    def __init__(
        self,
        dim: int,
        grid_size: int | tuple[int, int],
        temperature: float = 10000.0,
        num_prefix: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        gh, gw = grid_size
        assert dim % 4 == 0
        self.dim = dim
        self.num_tokens = gh * gw
        self.num_prefix = num_prefix

        quarter = dim // 4
        freq = temperature ** -(torch.arange(quarter, device=device, dtype=torch.float32) / quarter)
        pos_h = torch.arange(gh, device=device, dtype=torch.float32).repeat_interleave(gw)
        pos_w = torch.arange(gw, device=device, dtype=torch.float32).repeat(gh)
        angle_h = pos_h[:, None] * freq
        angle_w = pos_w[:, None] * freq
        emb = torch.cat([angle_h.sin(), angle_h.cos(), angle_w.sin(), angle_w.cos()], dim=1)
        if num_prefix:
            emb = torch.cat([emb.new_zeros(num_prefix, dim), emb], dim=0)
        self.register_buffer("weight", emb[None].to(dtype), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1:] == (self.num_prefix + self.num_tokens, self.dim)
        return x + self.weight.to(x.dtype)


class RoPE2D(nn.Module):
    """
    Args:
        head_dim: Per-head dimension, divisible by 4.
        grid_size: Token grid side, or a (height, width) pair.
        temperature: Base of the frequency ladder.
        num_prefix: Number of leading non-spatial tokens, left unrotated.
        device: Buffer device.
        dtype: Buffer dtype.
    """

    def __init__(
        self,
        head_dim: int,
        grid_size: int | tuple[int, int],
        temperature: float = 100.0,
        num_prefix: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        gh, gw = grid_size
        assert head_dim % 4 == 0
        self.head_dim = head_dim
        self.num_tokens = gh * gw
        self.num_prefix = num_prefix
        self.quarter = head_dim // 4

        freq = temperature ** -(torch.arange(self.quarter, device=device, dtype=torch.float32) / self.quarter)
        pos_h = torch.arange(gh, device=device, dtype=torch.float32).repeat_interleave(gw)
        pos_w = torch.arange(gw, device=device, dtype=torch.float32).repeat(gh)
        angle_h = pos_h[:, None] * freq
        angle_w = pos_w[:, None] * freq
        angle = torch.cat([angle_h, angle_h, angle_w, angle_w], dim=1)
        if num_prefix:
            angle = torch.cat([angle.new_zeros(num_prefix, head_dim), angle], dim=0)
        self.register_buffer("cos", angle.cos()[None, None].to(dtype), persistent=False)
        self.register_buffer("sin", angle.sin()[None, None].to(dtype), persistent=False)

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unflatten(-1, (2, 2, self.quarter))
        x1, x2 = x.unbind(dim=-2)
        return torch.stack((-x2, x1), dim=-2).flatten(-3)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.num_prefix + self.num_tokens
        assert q.ndim == 4 and k.ndim == 4
        assert q.shape[-2:] == (n, self.head_dim) and k.shape[-2:] == (n, self.head_dim)
        cos, sin = self.cos.to(q.dtype), self.sin.to(q.dtype)
        q = torch.addcmul(q * cos, self._rotate(q), sin)
        k = torch.addcmul(k * cos, self._rotate(k), sin)
        return q, k
