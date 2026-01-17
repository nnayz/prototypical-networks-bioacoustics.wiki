# V3 Architecture

V3 implements an Audio Spectrogram Transformer (AST) for few-shot bioacoustic event detection, replacing the convolutional encoder with a vision transformer adapted for audio.

## Overview

**Purpose**: Explore transformer-based approaches for audio classification

**Key Characteristics**:
- **2D Patch Embedding** for spectrograms
- **Transformer Encoder** (6 layers, 6 heads)
- **Positional Embeddings** (learnable)
- **CLS Token** or mean pooling
- **Variable-length support** via position interpolation
- **Trained from scratch** (no pretrained weights)

**Inspiration**: Based on Vision Transformer (ViT) and Audio Spectrogram Transformer (AST) research.

## Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                       V3 AST ARCHITECTURE                             │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Input: (B, 128, T)                                                 │
│    Log-mel or PCEN spectrogram                                      │
│    ↓                                                                 │
│  Reshape: (B, 1, 128, T)                                            │
│    ↓                                                                 │
│  ┌────────────────────────────────────────────────┐                 │
│  │         PATCH EMBEDDING                        │                 │
│  ├────────────────────────────────────────────────┤                 │
│  │                                                │                 │
│  │  Conv2D(kernel=8×2, stride=8×2):               │                 │
│  │    (B, 1, 128, T) → (B, 384, 16, T/2)          │                 │
│  │                                                │                 │
│  │  Flatten patches:                              │                 │
│  │    (B, 384, 16, T/2) → (B, 384, 16×T/2)        │                 │
│  │                                                │                 │
│  │  Transpose:                                    │                 │
│  │    (B, 384, N) → (B, N, 384)                   │                 │
│  │                                                │                 │
│  │  where N = (128/8) × (T/2) = 16 × T/2          │                 │
│  │                                                │                 │
│  └────────────────────────────────────────────────┘                 │
│    ↓                                                                 │
│  Patch Embeddings: (B, N, 384)                                      │
│    ↓                                                                 │
│  ┌────────────────────────────────────────────────┐                 │
│  │        ADD CLS TOKEN                           │                 │
│  ├────────────────────────────────────────────────┤                 │
│  │                                                │                 │
│  │  CLS Token: (1, 1, 384)  (learnable)           │                 │
│  │  Expand to batch: (B, 1, 384)                  │                 │
│  │  Concat: (B, N+1, 384)                         │                 │
│  │                                                │                 │
│  └────────────────────────────────────────────────┘                 │
│    ↓                                                                 │
│  ┌────────────────────────────────────────────────┐                 │
│  │      ADD POSITIONAL EMBEDDINGS                 │                 │
│  ├────────────────────────────────────────────────┤                 │
│  │                                                │                 │
│  │  Pos Embed: (1, N+1, 384)  (learnable)         │                 │
│  │  Add: x = x + pos_embed                        │                 │
│  │  Dropout(0.1)                                  │                 │
│  │                                                │                 │
│  └────────────────────────────────────────────────┘                 │
│    ↓                                                                 │
│  ┌────────────────────────────────────────────────┐                 │
│  │       TRANSFORMER ENCODER (6 layers)           │                 │
│  ├────────────────────────────────────────────────┤                 │
│  │                                                │                 │
│  │  For each layer:                               │                 │
│  │    ┌──────────────────────────────┐            │                 │
│  │    │  Layer Norm                  │            │                 │
│  │    │    ↓                          │            │                 │
│  │    │  Multi-Head Self-Attention   │            │                 │
│  │    │    (6 heads, dim=384)         │            │                 │
│  │    │    Q, K, V = x @ W_q/k/v      │            │                 │
│  │    │    Attn = Softmax(QK^T/√d)    │            │                 │
│  │    │    Out = Attn @ V             │            │                 │
│  │    │    ↓                          │            │                 │
│  │    │  + Residual Connection        │            │                 │
│  │    │    ↓                          │            │                 │
│  │    │  Layer Norm                  │            │                 │
│  │    │    ↓                          │            │                 │
│  │    │  Feed-Forward Network        │            │                 │
│  │    │    FC(384 → 1536) + GELU     │            │                 │
│  │    │    Dropout(0.1)              │            │                 │
│  │    │    FC(1536 → 384)            │            │                 │
│  │    │    ↓                          │            │                 │
│  │    │  + Residual Connection        │            │                 │
│  │    └──────────────────────────────┘            │                 │
│  │                                                │                 │
│  │  Output: (B, N+1, 384)                         │                 │
│  │                                                │                 │
│  └────────────────────────────────────────────────┘                 │
│    ↓                                                                 │
│  Layer Norm                                                         │
│    ↓                                                                 │
│  ┌────────────────────────────────────────────────┐                 │
│  │           POOLING                              │                 │
│  ├────────────────────────────────────────────────┤                 │
│  │                                                │                 │
│  │  Option 1 (CLS Token):                         │                 │
│  │    Extract x[:, 0, :]  → (B, 384)              │                 │
│  │                                                │                 │
│  │  Option 2 (Mean Pooling):                      │                 │
│  │    Mean(x[:, 1:, :], dim=1)  → (B, 384)        │                 │
│  │                                                │                 │
│  └────────────────────────────────────────────────┘                 │
│    ↓                                                                 │
│  Embedding: (B, 384)                                                │
│    ↓                                                                 │
│  ┌────────────────────────────────────────────────┐                 │
│  │     PROTOTYPICAL COMPUTATION                   │                 │
│  ├────────────────────────────────────────────────┤                 │
│  │                                                │                 │
│  │  Same as V1:                                   │                 │
│  │    - Compute prototypes (mean per class)       │                 │
│  │    - Euclidean distance                        │                 │
│  │    - Logits = -distance                        │                 │
│  │    - Cross-entropy loss                        │                 │
│  │                                                │                 │
│  └────────────────────────────────────────────────┘                 │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

## Key Components

### 1. Patch Embedding

Converts 2D spectrogram into sequence of patch embeddings:

```python
class PatchEmbed(nn.Module):
    """
    2D patch embedding for log-mel spectrograms.

    Divides spectrogram into non-overlapping patches and projects
    each patch to embedding dimension.

    Args:
        patch_size: (freq_patch, time_patch) tuple
        embed_dim: Embedding dimension (384)

    Example:
        Input: (B, 1, 128, 86)  # 128 mels, 86 time frames
        Patch: (8, 2)           # 8 freq bins, 2 time frames
        Output: (B, 384, 16, 43) → (B, 688, 384) after flattening
                                    (16 freq patches × 43 time patches)
    """

    def __init__(self, patch_size=(8, 2), embed_dim=384):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True
        )

    def forward(self, x):
        """
        Args:
            x: (B, 1, freq, time)
        Returns:
            patches: (B, embed_dim, grid_freq, grid_time)
        """
        return self.proj(x)
```

**Visualization**:
```
Input Spectrogram (128 × 86):
┌──────────────────────────────┐
│ ████████████████████████████ │ ← 128 mel bins
│ ████████████████████████████ │
│ ████████████████████████████ │
│ ░░░░░░░░░░░░░░░░░░░░░░░░░░░░ │
└──────────────────────────────┘
        ↑ 86 time frames

After Patching (8×2 patches):
┌─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┐
│█│█│█│█│█│█│█│█│█│█│█│█│█│ ← 16 freq patches
├─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┤
│░│░│░│░│░│░│░│░│░│░│░│░│░│
└─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┘
  ↑ 43 time patches

Result: 16 × 43 = 688 patches, each of dimension 384
```

### 2. CLS Token

Learnable classification token prepended to sequence:

```python
# Initialize CLS token (learnable parameter)
self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

# During forward pass
cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (B, 1, 384)
x = torch.cat((cls_tokens, patch_embeddings), dim=1)    # (B, N+1, 384)
```

**Purpose**:
- Aggregates information from all patches via self-attention
- Used for classification (final embedding)
- Learned during training

**Alternative**: Mean pooling over all patch embeddings (can be enabled via config)

### 3. Positional Embeddings

Learnable position encoding to retain spatial information:

```python
# Initialize positional embeddings
num_patches = (freq // patch_freq) × (time // patch_time)
self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, embed_dim))

# Add to input
x = x + self.pos_embed
x = self.pos_drop(x)
```

**Position Interpolation**:

For variable-length inputs, position embeddings are interpolated:

```python
def _interpolate_pos_embed(self, grid_freq, grid_time):
    """
    Interpolate position embeddings for different input sizes.

    Enables handling of variable-length audio segments.
    """
    if (grid_freq, grid_time) == self.grid_size:
        return self.pos_embed  # No interpolation needed

    # Separate CLS token position
    cls_pos = self.pos_embed[:, :1]
    patch_pos = self.pos_embed[:, 1:]

    # Reshape to 2D grid
    patch_pos = patch_pos.reshape(1, self.grid_size[0], self.grid_size[1], -1)
    patch_pos = patch_pos.permute(0, 3, 1, 2)  # (1, D, H, W)

    # Bilinear interpolation
    patch_pos = F.interpolate(
        patch_pos,
        size=(grid_freq, grid_time),
        mode='bilinear',
        align_corners=False
    )

    # Flatten back to sequence
    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, embed_dim)

    # Concatenate with CLS position
    return torch.cat((cls_pos, patch_pos), dim=1)
```

### 4. Transformer Encoder

Standard transformer encoder layers:

```python
# Create transformer encoder layer
encoder_layer = nn.TransformerEncoderLayer(
    d_model=384,           # Embedding dimension
    nhead=6,               # Number of attention heads
    dim_feedforward=1536,  # FFN hidden dimension (4× embed_dim)
    dropout=0.1,
    activation='gelu',
    batch_first=True,
    norm_first=True        # Pre-LayerNorm (more stable)
)

# Stack 6 layers
self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)
```

**Each Layer**:
1. **Layer Norm** → normalize inputs
2. **Multi-Head Self-Attention** → attend to all patches
3. **Residual Connection** → add input to attention output
4. **Layer Norm** → normalize
5. **Feed-Forward Network** → MLP with GELU activation
6. **Residual Connection** → add input to FFN output

### 5. Multi-Head Self-Attention

Core component of transformer:

```python
def multi_head_attention(x, num_heads=6, embed_dim=384):
    """
    Multi-head self-attention mechanism.

    Args:
        x: (B, N, D) input sequence
        num_heads: Number of attention heads
        embed_dim: Embedding dimension

    Returns:
        out: (B, N, D) attended sequence
    """
    B, N, D = x.shape
    head_dim = D // num_heads  # 384 / 6 = 64

    # Linear projections
    Q = x @ W_q  # (B, N, D)
    K = x @ W_k  # (B, N, D)
    V = x @ W_v  # (B, N, D)

    # Reshape for multi-head: (B, N, D) → (B, num_heads, N, head_dim)
    Q = Q.reshape(B, N, num_heads, head_dim).transpose(1, 2)
    K = K.reshape(B, N, num_heads, head_dim).transpose(1, 2)
    V = V.reshape(B, N, num_heads, head_dim).transpose(1, 2)

    # Scaled dot-product attention
    scores = (Q @ K.transpose(-2, -1)) / sqrt(head_dim)  # (B, num_heads, N, N)
    attn_weights = softmax(scores, dim=-1)               # (B, num_heads, N, N)
    out = attn_weights @ V                               # (B, num_heads, N, head_dim)

    # Concatenate heads: (B, num_heads, N, head_dim) → (B, N, D)
    out = out.transpose(1, 2).reshape(B, N, D)

    # Output projection
    out = out @ W_o

    return out
```

**Attention Visualization**:

```
Query (CLS token) attending to patches:

    Patch1  Patch2  Patch3  ... PatchN
CLS  0.05    0.20    0.15   ...  0.01   ← Attention weights
     ───     ████    ███    ...  ─      (sum to 1.0)

Interpretation: CLS token attends strongly to Patch2 (likely contains
bird call), moderately to Patch3, and weakly to others.
```

### 6. Feed-Forward Network

MLP applied to each position independently:

```python
# FFN in transformer layer
self.ffn = nn.Sequential(
    nn.Linear(embed_dim, mlp_dim),    # 384 → 1536
    nn.GELU(),                         # Gaussian Error Linear Unit
    nn.Dropout(dropout),
    nn.Linear(mlp_dim, embed_dim),     # 1536 → 384
    nn.Dropout(dropout)
)
```

**GELU Activation**:
- Gaussian Error Linear Unit
- Smoother than ReLU
- Better for transformers

## Training Configuration

### Default Hyperparameters

From [conf/arch/v3.yaml](../conf/arch/v3.yaml):

```yaml
arch:
  name: v3

  model:
    encoder_type: transformer
    n_mels: 128
    embed_dim: 384
    depth: 6                 # Number of transformer layers
    num_heads: 6             # Attention heads
    mlp_dim: 1536            # FFN hidden dimension (4× embed_dim)
    patch_freq: 8            # Frequency patch size
    patch_time: 2            # Time patch size
    max_time_bins: 32        # Expected time dimension
    dropout: 0.1
    pooling: cls             # 'cls' or 'mean'

  training:
    max_epochs: 50
    learning_rate: 0.0005    # Lower LR for transformer
    weight_decay: 0.05       # Higher weight decay
    optimizer: adamw
    scheduler: cosine
    warmup_epochs: 5         # Learning rate warmup
    gradient_clip_val: 1.0

  augmentation:
    enabled: false           # No augmentation for V3
```

### Learning Rate Warmup

Transformers benefit from learning rate warmup:

```python
if epoch < warmup_epochs:
    lr_scale = (epoch + 1) / warmup_epochs
    lr = base_lr * lr_scale
else:
    # Cosine annealing
    lr = cosine_anneal(epoch - warmup_epochs)
```

**Visualization**:
```
LR
^
|      /‾‾‾‾‾\____
|     /           \___
|    /                \
|   /
|  /
+------------------------> Epoch
0   5  10  20  30  40  50
    ↑
  Warmup
```

## Model Statistics

### Parameters

```python
Total Parameters: ~5M

Breakdown:
  Patch Embedding: ~3k (1 → 384, kernel 8×2)
  CLS Token: 384
  Positional Embeddings: ~264k (688 patches × 384)
  Transformer Layers (6×):
    - Attention: ~1.2M each
    - FFN: ~2.4M each
    - Total: ~3.6M × 6 = ~4.7M
  Total: ~5M
```

### Memory Requirements

**Training**:
- Model: ~20MB
- Batch (100 samples): ~50MB
- Attention maps: ~2GB (quadratic in sequence length)
- Gradients: ~20MB
- **Total**: ~6GB VRAM

**Inference**:
- Model: ~20MB
- Single sample: ~30MB (attention maps)
- **Total**: ~50MB

### Computational Complexity

**Attention Complexity**: $O(N^2 \cdot D)$ where $N$ = number of patches

For typical input (128 mels × 86 frames):
- Patches: $N = (128/8) \times (86/2) = 16 \times 43 = 688$
- Attention: $O(688^2 \times 384) \approx 182M$ operations per layer
- Total (6 layers): ~1.1B FLOPs

**Comparison with V1/V2**:
- V1: ~240M FLOPs
- V2: ~300M FLOPs
- V3: ~1.1B FLOPs (more compute-intensive)

## Strengths and Weaknesses

### Strengths

✅ **Global Context**
- Self-attention sees entire spectrogram
- Can capture long-range dependencies
- Better for complex vocalizations

✅ **Variable Length**
- Position interpolation handles different lengths
- Flexible input size
- Useful for variable-duration events

✅ **Interpretable**
- Attention weights show what model focuses on
- Can visualize which patches are important
- Helps understand model decisions

✅ **State-of-the-Art Architecture**
- Based on successful ViT and AST research
- Proven effective for audio tasks
- Modern ML approach

### Weaknesses

❌ **Data Hungry**
- Transformers require more data than CNNs
- May underfit on small few-shot datasets
- Benefits from pretraining (not used here)

❌ **Computationally Expensive**
- Quadratic attention complexity
- Slower training and inference
- Higher memory usage

❌ **Harder to Train**
- Requires careful hyperparameter tuning
- Sensitive to learning rate and warmup
- More prone to instability

❌ **Larger Model**
- 10× more parameters than V1
- May overfit without regularization
- Longer to converge

## Comparison with V1/V2

| Aspect | V1 | V2 | V3 |
|--------|----|----|-----|
| **Architecture** | ResNet | ResNet + Attention | Transformer |
| **Encoder Type** | Convolutional | Convolutional | Self-Attention |
| **Receptive Field** | Local (conv kernels) | Local + Attention | Global (all patches) |
| **Embedding Dim** | 2048 | 1024 | 384 |
| **Parameters** | ~0.5M | ~3M | ~5M |
| **Memory** | ~2GB | ~4GB | ~6GB |
| **Complexity** | ~240M FLOPs | ~300M FLOPs | ~1.1B FLOPs |
| **Variable Length** | Via pooling | Via pooling | Native support |
| **Interpretability** | Low | Medium (attention) | High (attention maps) |

## Usage Examples

### Basic Training

```bash
# Train V3 with default settings
g5 train v3 --exp-name v3_baseline
```

### Use Mean Pooling

```bash
# Use mean pooling instead of CLS token
g5 train v3 --exp-name v3_mean_pool \
    arch.model.pooling=mean
```

### Adjust Transformer Depth

```bash
# Train with more layers (deeper transformer)
g5 train v3 --exp-name v3_deep \
    arch.model.depth=12
```

### Change Patch Size

```bash
# Use larger patches (fewer tokens, faster training)
g5 train v3 --exp-name v3_large_patches \
    arch.model.patch_freq=16 \
    arch.model.patch_time=4
```

### Adjust Learning Rate

```bash
# Train with different LR and warmup
g5 train v3 --exp-name v3_lr \
    arch.training.learning_rate=0.0001 \
    arch.training.warmup_epochs=10
```

## Attention Visualization

V3 provides interpretable attention weights. Here's how to visualize them:

```python
# Extract attention from CLS token to patches
attention_weights = model.transformer.layers[-1].self_attn.attention_weights
cls_attention = attention_weights[:, :, 0, 1:]  # (B, num_heads, num_patches)

# Average across heads
avg_attention = cls_attention.mean(dim=1)  # (B, num_patches)

# Reshape to 2D grid
grid_freq = 16  # 128 / 8
grid_time = 43  # 86 / 2
attention_map = avg_attention.reshape(grid_freq, grid_time)

# Visualize
plt.imshow(attention_map.cpu().detach().numpy(), cmap='hot')
plt.title('CLS Token Attention Heatmap')
plt.xlabel('Time Patches')
plt.ylabel('Frequency Patches')
plt.colorbar()
plt.show()
```

**Example Output**:
```
Frequency
    ^
    │  ░░░░░░░░░░░░░░░░░░░░░░░░░░
    │  ░░░░░░░░░░░░░░░░░░░░░░░░░░
    │  ░░░░██████████░░░░░░░░░░░░  ← High attention to bird call
    │  ░░░░██████████░░░░░░░░░░░░
    │  ░░░░░░░░░░░░░░░░░░░░░░░░░░
    │  ░░░░░░░░░░░░░░░░░░░░░░░░░░
    └──────────────────────────────> Time
```

## Implementation Files

**Main Architecture**:
- [archs/v3/arch.py:19-35](../archs/v3/arch.py#L19-L35) - PatchEmbed
- [archs/v3/arch.py:37-126](../archs/v3/arch.py#L37-L126) - ASTEncoder
- [archs/v3/arch.py:128-226](../archs/v3/arch.py#L128-L226) - ProtoNetV3

**Training Logic**:
- [archs/v3/lightning_module.py](../archs/v3/lightning_module.py) - PyTorch Lightning module

**Configuration**:
- [conf/arch/v3.yaml](../conf/arch/v3.yaml) - Default hyperparameters

## Related Pages

- **[Architecture Overview](Architecture-Overview)** - Compare all architectures
- **[V1 Architecture](V1-Architecture)** - ResNet baseline
- **[V2 Architecture](V2-Architecture)** - ResNet + Attention
- **[Training Guide](Training-Guide)** - How to train V3
- **[Configuration](Configuration)** - Config parameters

## References

1. **Vision Transformer (ViT)**: Dosovitskiy et al., 2021 - "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"

2. **Audio Spectrogram Transformer (AST)**: Gong et al., 2021 - "AST: Audio Spectrogram Transformer"

3. **Attention Is All You Need**: Vaswani et al., 2017 - Original transformer paper

---

*V3 explores transformer-based approaches for audio classification, offering global context and interpretability at the cost of computational complexity.*
