import torch
from torch import nn


class SwiGLU(nn.Module):
    """
    Args:
        in_features: Input dimension.
        hidden_features: Inner dimension. Defaults to 2/3 * mlp_ratio * in_features, rounded.
        out_features: Output dimension. Defaults to in_features.
        act_layer: Activation class or instance.
        bias: Bias for both projections, or a (gate_up, down) pair.
        drop: Dropout probability on the output.
        mlp_ratio: Expansion used when hidden_features is None.
        pre_norm_layer: Norm class applied to the input, or None.
        device: Parameter device.
        dtype: Parameter dtype.
    """
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: type[nn.Module] | nn.Module = nn.SiLU,
        bias: bool | tuple[bool, bool] = True,
        drop: float = 0.0,
        mlp_ratio: float = 4.0,
        pre_norm_layer: type[nn.Module] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        out_features = in_features if out_features is None else out_features
        hidden_features = round(2 * mlp_ratio * in_features / 3) if hidden_features is None else hidden_features
        assert 0.0 <= drop < 1.0
        if isinstance(bias, bool):
            bias = (bias, bias)

        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features

        factory = {"device": device, "dtype": dtype}
        self.pre_norm = pre_norm_layer(in_features, **factory) if pre_norm_layer else nn.Identity()
        self.gate_up_proj = nn.Linear(in_features, 2 * hidden_features, bias=bias[0], **factory)
        self.act = act_layer() if isinstance(act_layer, type) else act_layer
        self.down_proj = nn.Linear(hidden_features, out_features, bias=bias[1], **factory)
        self.drop = nn.Dropout(drop) if drop > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] == self.in_features
        x = self.pre_norm(x)
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.drop(self.down_proj(self.act(gate) * up))


class MLP(nn.Module):
    """
    Args:
        in_features: Input dimension.
        hidden_features: Inner dimension. Defaults to mlp_ratio * in_features, rounded.
        out_features: Output dimension. Defaults to in_features.
        act_layer: Activation class or instance.
        bias: Bias for both projections, or an (up, down) pair.
        drop: Dropout probability on the output.
        mlp_ratio: Expansion used when hidden_features is None.
        pre_norm_layer: Norm class applied to the input, or None.
        device: Parameter device.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: type[nn.Module] | nn.Module = nn.GELU,
        bias: bool | tuple[bool, bool] = True,
        drop: float = 0.0,
        mlp_ratio: float = 4.0,
        pre_norm_layer: type[nn.Module] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        out_features = in_features if out_features is None else out_features
        hidden_features = round(mlp_ratio * in_features) if hidden_features is None else hidden_features
        assert 0.0 <= drop < 1.0
        if isinstance(bias, bool):
            bias = (bias, bias)

        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features

        factory = {"device": device, "dtype": dtype}
        self.pre_norm = pre_norm_layer(in_features, **factory) if pre_norm_layer else nn.Identity()
        self.up_proj = nn.Linear(in_features, hidden_features, bias=bias[0], **factory)
        self.act = act_layer() if isinstance(act_layer, type) else act_layer
        self.down_proj = nn.Linear(hidden_features, out_features, bias=bias[1], **factory)
        self.drop = nn.Dropout(drop) if drop > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] == self.in_features
        x = self.pre_norm(x)
        return self.drop(self.down_proj(self.act(self.up_proj(x))))
