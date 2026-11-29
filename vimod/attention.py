import torch
from torch import nn
import torch.nn.functional as F

class Attention(nn.Module):
    """
    Args:
        dim: Feature dimension.
        num_heads: Number of query heads.
        num_kv_heads: Number of key/value heads. Defaults to num_heads.
        bias: Bias for both projections, or a (qkv, proj) pair.
        drop: Dropout probability on the output.
        qk_norm_layer: Norm class applied per head to queries and keys, or None.
        pre_norm_layer: Norm class applied to the input, or None.
        rope: RoPE2D instance, or None.
        device: Parameter device.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        bias: bool | tuple[bool, bool] = True,
        drop: float = 0.0,
        qk_norm_layer: type[nn.Module] | None = None,
        pre_norm_layer: type[nn.Module] | None = None,
        rope: nn.Module | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        assert dim % num_heads == 0 and num_heads % num_kv_heads == 0
        assert 0.0 <= drop < 1.0
        if isinstance(bias, bool):
            bias = (bias, bias)

        head_dim = dim // num_heads
        kv_dim = num_kv_heads * head_dim
        if rope is not None:
            assert rope.head_dim == head_dim
            rope.to(device=device)

        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.qkv_split = (dim, kv_dim, kv_dim)

        factory = {"device": device, "dtype": dtype}
        self.pre_norm = pre_norm_layer(dim, **factory) if pre_norm_layer else nn.Identity()
        self.qkv = nn.Linear(dim, dim + 2 * kv_dim, bias=bias[0], **factory)
        self.q_norm = qk_norm_layer(head_dim, **factory) if qk_norm_layer else nn.Identity()
        self.k_norm = qk_norm_layer(head_dim, **factory) if qk_norm_layer else nn.Identity()
        self.rope = rope
        self.proj = nn.Linear(dim, dim, bias=bias[1], **factory)
        self.drop = nn.Dropout(drop) if drop > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3 and x.shape[-1] == self.dim
        x = self.pre_norm(x)
        b, n, _ = x.shape
        q, k, v = self.qkv(x).split(self.qkv_split, dim=-1)
        q = q.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        k = k.unflatten(-1, (self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v.unflatten(-1, (self.num_kv_heads, self.head_dim)).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope(q, k)
        x = F.scaled_dot_product_attention(q, k, v, enable_gqa=self.num_kv_heads != self.num_heads)
        return self.drop(self.proj(x.transpose(1, 2).reshape(b, n, self.dim)))