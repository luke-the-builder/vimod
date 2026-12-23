# vimod

<p align="center">
  <img src="./logo.png" alt="vimod" width="300">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
  <a href="https://www.apache.org/licenses/LICENSE-2.0">
    <img src="https://img.shields.io/badge/License-Apache_2.0-D22128?style=for-the-badge&logo=apache&logoColor=white">
  </a>
  <a href="https://pepy.tech/projects/vimod">
    <img src="https://img.shields.io/pepy/dt/vimod?style=for-the-badge&label=Downloads&color=2ea44f&logo=pypi&logoColor=white" alt="PyPI Downloads">
  </a>
</p>

## What is this?

`vimod` provides clean, modular building blocks for custom Vision Transformers in PyTorch. No model zoos, no pretrained weights, no heavy frameworks - just readable, production-grade components designed to be mixed, matched, and hacked on.

## Quickstart

```bash
pip install vimod
```

## Examples

See full example codes in [examples](./examples).
Docs will be added soon.

### Transformer Block with Pre-Norm and DropPath

```python
class Block(nn.Module):
    def __init__(self, dim, heads, drop_path=0.0):
        super().__init__()
        self.attn = Attention(dim, heads, pre_norm_layer=nn.LayerNorm)
        self.mlp = MLP(dim, pre_norm_layer=nn.LayerNorm)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path(self.attn(x))
        x = x + self.drop_path(self.mlp(x))
        return x
```

### ViT Architecture with Patch Embedding, Positional Embedding, and Classification Head

```python
class ViT(nn.Module):
    def __init__(self, image_size, patch_size, dim, depth, heads, num_classes):
        super().__init__()
        grid = image_size // patch_size

        self.patch_embed = PatchEmbed(3, dim, patch_size)
        self.pos_embed = SinCosPosEmbed(dim, grid)
        self.blocks = Stack(Block, depth=depth, dim=dim, heads=heads, drop_path=0.1)
        self.head = MeanPoolHead(dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.pos_embed(x)
        x = self.blocks(x)
        return self.head(x)
```

### Optimizer with proper Weight Decay Handling

```python
optimizer = Optimizer(model, torch.optim.AdamW, lr=3e-4, weight_decay=0.05)
```

## Modules

| Module | What it does |
|---|---|
| `PatchEmbed` | Projects image patches into token embeddings. |
| `PrefixTokens` | Prepends learned prefix tokens (e.g., class or register tokens). |
| `LearnedAbsolutePosEmbed` | Adds learned absolute position embeddings to tokens. |
| `SinCosPosEmbed` | Adds fixed 2D sinusoidal position codes to tokens. |
| `RoPE2D` | Applies axial 2D rotary position embeddings to queries and keys. |
| `Attention` | Supports MHA, GQA, pre-norm, QK-norm, RoPE integration, causal and boolean/additive masks, per-head learnable attention scale, and XSA. |
| `MLP` / `SwiGLU` | Feed-forward blocks with optional pre-norm and activation layers. |
| `ReLU` / `ReLU6` / `SquaredReLU` / `LeakyReLU` / `ELU` / `CELU` / `SELU` / `GELU` / `GELUTanh` / `QuickGELU` / `SiLU` / `HardSwish` / `Mish` / `Sigmoid` / `HardSigmoid` / `LogSigmoid` / `Tanh` / `HardTanh` / `Softplus` / `Softsign` | Activations. |
| `PoolHead` | Pools spatial tokens and projects to output classes, with `mean`, `max` or `gem` pooling. |
| `MeanPoolHead` | Mean-pools spatial tokens and projects to output classes. |
| `ClsTokenHead` | Projects a single prefix token (class token by default) to output classes, agnostic to register count. |
| `DropPath` | Applies per-sample stochastic depth (drop path). |
| `PatchDropout` | Randomly drops a fraction of spatial tokens per sample during training, keeping prefix tokens. |
| `LayerScale` | Scales a residual branch by a learned per-channel vector with adjustable init. |
| `ReZero` | Scales a residual branch by a learned scalar with adjustable init (zero by default). |
| `PatchMerging` | Merges neighboring spatial tokens (like Swin) with a projection; supports padding and prefix tokens. |
| `PatchExpanding` | Expands tokens into a finer spatial grid, the inverse shape operation of `PatchMerging`. |
| `Stack` | Repeats any block class for a specified depth; list-valued kwargs are unrolled per block. |
| `LinearScheduler` / `CosineScheduler` | LR schedules with linear warmup and linear or cosine decay to a floor LR. |
| `Optimizer` | Wraps any `torch.optim` class with automatic weight-decay grouping. |

## Changelog

### v0.2.1 (2026-12-23)

- Added activations: `ReLU`, `ReLU6`, `SquaredReLU`, `LeakyReLU`, `ELU`, `CELU`, `SELU`, `GELU`, `GELUTanh`, `QuickGELU`, `SiLU`, `HardSwish`, `Mish`, `Sigmoid`, `HardSigmoid`, `LogSigmoid`, `Tanh`, `HardTanh`, `Softplus`, and `Softsign`

### v0.2.0 (2026-12-15)

- Added `PoolHead`, `PatchDropout`, `PatchMerging`, and `PatchExpanding`
- Added `LinearScheduler` and `CosineScheduler`
- `Attention` now supports causal attention, custom attention masks, learnable per-head attention scaling, and XSA
- Added configurable initialization for `PrefixTokens` and `LearnedAbsolutePosEmbed`
- `Stack` now supports custom kwargs per layer

### v0.1.2 (2026-12-02)

- Added `ClsTokenHead`, `LayerScale` and `ReZero`

### v0.1.1 (2026-11-29)

- **Initial release:** `PatchEmbed`, `LearnedAbsolutePosEmbed`, `SinCosPosEmbed`, `RoPE2D`, `Attention`, `MLP`, `SwiGLU`, `MeanPoolHead`, `PrefixTokens`, `DropPath`, `Stack`, `Optimizer`

## ⭐ Support the Project

Find it useful? Drop a star ⭐ to help others discover it.

## License
The project is licensed under the [Apache License 2.0](LICENSE).
