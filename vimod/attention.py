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
        is_causal: Causal masking by default when True.
        attn_mask: Default boolean or additive float attention mask, or None.
        learnable_scale: Learn a per-head attention scale, initialized to 1/sqrt(head_dim).
        exclusive: Exclusive self-attention, removing the value-direction component from the output.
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
        is_causal: bool = False,
        attn_mask: torch.Tensor | None = None,
        learnable_scale: bool = False,
        exclusive: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        assert num_heads >= 1 and num_kv_heads >= 1
        assert dim % num_heads == 0 and num_heads % num_kv_heads == 0
        assert 0.0 <= drop < 1.0
        if isinstance(bias, bool):
            bias = (bias, bias)
        assert len(bias) == 2

        head_dim = dim // num_heads
        kv_dim = num_kv_heads * head_dim
        if rope is not None:
            assert rope.head_dim == head_dim
            rope.to(device=device)
        if attn_mask is not None:
            assert attn_mask.dtype == torch.bool or attn_mask.is_floating_point()
            attn_mask = attn_mask.to(device=device)

        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.qkv_split = (dim, kv_dim, kv_dim)
        self.is_causal = is_causal
        self.learnable_scale = learnable_scale
        self.exclusive = exclusive
        self.register_buffer("attn_mask", attn_mask, persistent=False)

        factory = {"device": device, "dtype": dtype}
        self.pre_norm = pre_norm_layer(dim, **factory) if pre_norm_layer else nn.Identity()
        self.qkv = nn.Linear(dim, dim + 2 * kv_dim, bias=bias[0], **factory)
        self.q_norm = qk_norm_layer(head_dim, **factory) if qk_norm_layer else nn.Identity()
        self.k_norm = qk_norm_layer(head_dim, **factory) if qk_norm_layer else nn.Identity()
        self.rope = rope
        if learnable_scale:
            self.q_scale = nn.Parameter(torch.full((num_heads, 1, 1), head_dim**-0.5, device=device, dtype=dtype))
        self.proj = nn.Linear(dim, dim, bias=bias[1], **factory)
        self.drop = nn.Dropout(drop) if drop > 0.0 else nn.Identity()

    def no_weight_decay(self) -> set[str]:
        return {"q_scale"} if self.learnable_scale else set()

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool | None = None,
    ) -> torch.Tensor:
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

        mask = self.attn_mask if attn_mask is None else attn_mask
        causal = self.is_causal if is_causal is None else is_causal
        if mask is not None:
            assert mask.dtype == torch.bool or mask.is_floating_point()
            mask = mask.to(device=q.device) if mask.dtype == torch.bool else mask.to(device=q.device, dtype=q.dtype)
            if mask.ndim == 3 and mask.shape[0] == b:
                mask = mask.unsqueeze(1)
            if causal:
                causal_mask = torch.ones(n, n, dtype=torch.bool, device=q.device).tril()
                mask = mask & causal_mask if mask.dtype == torch.bool else torch.where(causal_mask, mask, float("-inf"))
                causal = False

        scale = None
        if self.learnable_scale:
            q = q * self.q_scale.to(q.dtype)
            scale = 1.0
        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal, scale=scale,
            enable_gqa=self.num_kv_heads != self.num_heads,
        )
        if self.exclusive:
            if self.num_kv_heads != self.num_heads:
                v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
            v = F.normalize(v, dim=-1)
            x = x - (x * v).sum(dim=-1, keepdim=True) * v
        return self.drop(self.proj(x.transpose(1, 2).reshape(b, n, self.dim)))
