import torch
from torch import nn


class PatchEmbed(nn.Module):
    """
    Args:
        in_channels: Input image channels.
        embed_dim: Token dimension.
        patch_size: Patch side, or a (height, width) pair.
        bias: Projection bias.
        device: Parameter device.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: int | tuple[int, int],
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        ph, pw = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.patch_size = (ph, pw)
        self.proj = nn.Linear(in_channels * ph * pw, embed_dim, bias=bias, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ph, pw = self.patch_size
        assert c == self.in_channels and h % ph == 0 and w % pw == 0
        x = x.reshape(b, c, h // ph, ph, w // pw, pw)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * ph * pw)
        return self.proj(x)


class PrefixTokens(nn.Module):
    """
    Args:
        dim: Token dimension.
        num_prefix: Number of prefix tokens.
        device: Parameter device.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        dim: int,
        num_prefix: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_prefix = num_prefix
        self.weight = nn.Parameter(torch.empty(1, num_prefix, dim, device=device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3 and x.shape[-1] == self.dim
        return torch.cat((self.weight.expand(x.shape[0], -1, -1), x), dim=1)

    def no_weight_decay(self) -> set[str]:
        return {"weight"}