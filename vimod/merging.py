import torch
from torch import nn
import torch.nn.functional as F


class PatchMerging(nn.Module):
    """
    Args:
        dim: Input token dimension.
        out_dim: Output token dimension. Defaults to 2 * dim.
        grid_size: Spatial grid side, or a (height, width) pair. Inferred if square when None.
        scale: Spatial merge factor, or a (height, width) pair.
        norm_layer: Norm class applied before projection, or None.
        bias: Projection bias.
        num_prefix: Number of leading non-spatial tokens.
        device: Parameter device.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        dim: int,
        out_dim: int | None = None,
        grid_size: int | tuple[int, int] | None = None,
        scale: int | tuple[int, int] = 2,
        norm_layer: type[nn.Module] | None = nn.LayerNorm,
        bias: bool = False,
        num_prefix: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if isinstance(scale, int):
            scale = (scale, scale)
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        sh, sw = scale
        out_dim = 2 * dim if out_dim is None else out_dim
        assert dim >= 1 and out_dim >= 1 and sh >= 1 and sw >= 1 and num_prefix >= 0
        if grid_size is not None:
            assert grid_size[0] >= 1 and grid_size[1] >= 1

        merged_dim = sh * sw * dim
        self.dim = dim
        self.out_dim = out_dim
        self.grid_size = grid_size
        self.scale = (sh, sw)
        self.num_prefix = num_prefix

        factory = {"device": device, "dtype": dtype}
        self.norm = norm_layer(merged_dim, **factory) if norm_layer else nn.Identity()
        self.proj = nn.Linear(merged_dim, out_dim, bias=bias, **factory)
        if num_prefix > 0:
            self.prefix_norm = norm_layer(dim, **factory) if norm_layer else nn.Identity()
            self.prefix_proj = nn.Linear(dim, out_dim, bias=bias, **factory)

    def forward(
        self,
        x: torch.Tensor,
        grid_size: int | tuple[int, int] | None = None,
    ) -> torch.Tensor:
        assert x.ndim in (3, 4) and x.shape[-1] == self.dim
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        grid = self.grid_size if grid_size is None else grid_size
        is_4d = x.ndim == 4

        if is_4d:
            assert self.num_prefix == 0
            b, h, w, _ = x.shape
            assert grid is None or (h, w) == grid
            prefix = None
        else:
            b, n, _ = x.shape
            assert n > self.num_prefix
            prefix = x[:, : self.num_prefix] if self.num_prefix else None
            x = x[:, self.num_prefix :]
            n_spatial = n - self.num_prefix
            if grid is None:
                h = w = int(n_spatial**0.5)
            else:
                h, w = grid
            assert h * w == n_spatial
            x = x.reshape(b, h, w, self.dim)

        sh, sw = self.scale
        pad_h = (sh - h % sh) % sh
        pad_w = (sw - w % sw) % sw
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
            h, w = h + pad_h, w + pad_w

        h_out, w_out = h // sh, w // sw
        x = x.reshape(b, h_out, sh, w_out, sw, self.dim)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, h_out, w_out, sh * sw * self.dim)
        x = self.proj(self.norm(x))

        if is_4d:
            return x
        x = x.reshape(b, h_out * w_out, self.out_dim)
        if prefix is not None:
            prefix = self.prefix_proj(self.prefix_norm(prefix))
            x = torch.cat((prefix, x), dim=1)
        return x


class PatchExpanding(nn.Module):
    """
    Args:
        dim: Input token dimension.
        out_dim: Output token dimension. Defaults to dim // 2.
        grid_size: Spatial grid side, or a (height, width) pair. Inferred if square when None.
        scale: Spatial expansion factor, or a (height, width) pair.
        norm_layer: Norm class applied after expansion, or None.
        bias: Projection bias.
        num_prefix: Number of leading non-spatial tokens.
        device: Parameter device.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        dim: int,
        out_dim: int | None = None,
        grid_size: int | tuple[int, int] | None = None,
        scale: int | tuple[int, int] = 2,
        norm_layer: type[nn.Module] | None = nn.LayerNorm,
        bias: bool = False,
        num_prefix: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if isinstance(scale, int):
            scale = (scale, scale)
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        sh, sw = scale
        if out_dim is None:
            assert dim % 2 == 0
            out_dim = dim // 2
        assert dim >= 1 and out_dim >= 1 and sh >= 1 and sw >= 1 and num_prefix >= 0
        if grid_size is not None:
            assert grid_size[0] >= 1 and grid_size[1] >= 1

        expanded_dim = sh * sw * out_dim
        self.dim = dim
        self.out_dim = out_dim
        self.grid_size = grid_size
        self.scale = (sh, sw)
        self.num_prefix = num_prefix

        factory = {"device": device, "dtype": dtype}
        self.proj = nn.Linear(dim, expanded_dim, bias=bias, **factory)
        self.norm = norm_layer(out_dim, **factory) if norm_layer else nn.Identity()
        if num_prefix > 0:
            self.prefix_proj = nn.Linear(dim, out_dim, bias=bias, **factory)
            self.prefix_norm = norm_layer(out_dim, **factory) if norm_layer else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        grid_size: int | tuple[int, int] | None = None,
    ) -> torch.Tensor:
        assert x.ndim in (3, 4) and x.shape[-1] == self.dim
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        grid = self.grid_size if grid_size is None else grid_size
        is_4d = x.ndim == 4

        if is_4d:
            assert self.num_prefix == 0
            b, h, w, _ = x.shape
            assert grid is None or (h, w) == grid
            prefix = None
        else:
            b, n, _ = x.shape
            assert n > self.num_prefix
            prefix = x[:, : self.num_prefix] if self.num_prefix else None
            x = x[:, self.num_prefix :]
            n_spatial = n - self.num_prefix
            if grid is None:
                h = w = int(n_spatial**0.5)
            else:
                h, w = grid
            assert h * w == n_spatial
            x = x.reshape(b, h, w, self.dim)

        sh, sw = self.scale
        h_out, w_out = h * sh, w * sw
        x = self.proj(x).reshape(b, h, w, sh, sw, self.out_dim)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, h_out, w_out, self.out_dim)
        x = self.norm(x)

        if is_4d:
            return x
        x = x.reshape(b, h_out * w_out, self.out_dim)
        if prefix is not None:
            prefix = self.prefix_norm(self.prefix_proj(prefix))
            x = torch.cat((prefix, x), dim=1)
        return x
