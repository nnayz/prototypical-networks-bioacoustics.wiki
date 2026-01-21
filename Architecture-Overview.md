# Architecture Overview

This page compares the four model architectures (V1, V2, V3, V4) implemented in this project.

## Quick Comparison

| Feature | V1: ResNet Baseline | V2: ResNet + Attention | V3: Audio Transformer | V4: EfficientNet-B1 |
|---------|-------------------|----------------------|---------------------|---------------------|
| **Encoder Type** | Simple ResNet | ResNet + Attention | Transformer (AST) | EfficientNet-B1 (pretrained) |
| **Embedding Dim** | 2048 | 1024 | 384 | 2048 |
| **Distance Metric** | Euclidean (fixed) | Learnable MLP | Euclidean (fixed) | Euclidean (fixed) |
| **Attention** | None | Channel + Temporal | Multi-head Self-Attention | Built-in SE blocks |
| **Pooling** | Adaptive Average | Dual (GAP + GMP) | CLS token or Mean | Global Average |
| **Augmentation** | None | SpecAugment + Noise | None | None |
| **Pretraining** | None | None | None | ImageNet |
| **Parameters** | ~0.5M | ~3M | ~5M | ~8M |
| **Training Epochs** | 200 | 50 | 50 | 200 |
| **Training Time** | ~3-4 hours | ~4-5 hours | ~5-6 hours | ~2-3 hours |
| **Use Case** | Baseline, fast experiments | Best performance | Research, exploration | Efficient pretrained encoder |

## Architecture Details

### V1: ResNet Baseline

**Purpose**: Simple, reliable baseline matching DCASE approach

**Architecture**:
```
Input (128 mels × T frames)
  ↓
Conv3x3 (1→64 channels)
  ↓
BasicBlock (64→128) + MaxPool
  ↓
BasicBlock (128→64) + MaxPool
  ↓
BasicBlock (64→64) + MaxPool
  ↓
AdaptiveAvgPool
  ↓
Flatten → 2048-dim embedding
```

**Key Features**:
- 3-layer BasicBlocks with residual connections
- Batch normalization + LeakyReLU
- Dropout for regularization
- Fixed Euclidean distance

**Strengths**:
- ✅ Fast training
- ✅ Stable convergence
- ✅ Low memory usage
- ✅ Good baseline performance

**Weaknesses**:
- ❌ No attention mechanisms
- ❌ Fixed distance metric
- ❌ Limited representation capacity

→ **[V1 Architecture](V1-Architecture)** for detailed explanation

### V2: ResNet + Attention

**Purpose**: Enhanced architecture with attention and learnable distance

**Architecture**:
```
Input (128 mels × T frames)
  ↓
Conv3x3 (1→64)
  ↓
ResNetBlock (64→64) + ChannelAttention
  ↓
ResNetBlock (64→128) + ChannelAttention + MaxPool
  ↓
ResNetBlock (128→256) + ChannelAttention + MaxPool
  ↓
ResNetBlock (256→512) + ChannelAttention + MaxPool
  ↓
TemporalAttention (over time dimension)
  ↓
Dual Pooling (GAP + GMP) → Concat
  ↓
FC → 1024-dim embedding (L2-normalized)
  ↓
LearnableDistanceMetric (MLP)
```

**Key Features**:
- **Channel Attention**: Squeeze-and-Excitation mechanism
- **Temporal Attention**: Focus on important time frames
- **Dual Pooling**: GAP + GMP for richer representations
- **Learnable Distance**: MLP learns similarity metric
- **Data Augmentation**: SpecAugment + Gaussian noise

**Strengths**:
- ✅ Best performance
- ✅ Adaptive attention mechanisms
- ✅ Learnable distance metric
- ✅ Regularization via augmentation

**Weaknesses**:
- ❌ More parameters (~3M)
- ❌ Longer training time
- ❌ Higher memory usage

→ **[V2 Architecture](V2-Architecture)** for detailed explanation

### V3: Audio Spectrogram Transformer

**Purpose**: Transformer-based approach for audio spectrograms

**Architecture**:
```
Input (128 mels × T frames)
  ↓
PatchEmbed (Conv2D: 1→384, kernel=8×2)
  → Patches: (Freq/8) × (Time/2)
  ↓
Add CLS token
  ↓
Add Positional Embeddings (learnable)
  ↓
Transformer Encoder (6 layers):
  - Multi-Head Attention (6 heads)
  - Feed-Forward (MLP dim=1536)
  - Layer Norm + Residual
  ↓
Extract CLS token (or mean pooling)
  ↓
384-dim embedding
```

**Key Features**:
- **2D Patch Embedding**: Spectrogram → patches (8×2)
- **Positional Embeddings**: Learnable position encoding
- **Multi-Head Attention**: 6 heads, 6 layers
- **CLS Token**: Classification token pooling
- **Variable Length**: Interpolates pos embeddings

**Strengths**:
- ✅ Global context via self-attention
- ✅ Variable-length input support
- ✅ State-of-the-art architecture
- ✅ Interpretable attention weights

**Weaknesses**:
- ❌ Most parameters (~5M)
- ❌ Requires more data
- ❌ Slower inference
- ❌ Harder to train from scratch

→ **[V3 Architecture](V3-Architecture)** for detailed explanation

### V4: EfficientNet-B1

**Purpose**: Leverage EfficientNet's compound scaling and ImageNet pretraining

**Architecture**:
```
Input (128 mels × T frames)
  ↓
Reshape: (B, 1, T, 128)
  ↓
Replicate to 3 channels: (B, 3, T, 128)
  ↓
EfficientNet-B1 Backbone:
  - MBConv blocks (Mobile Inverted Bottleneck)
  - Squeeze-and-Excitation attention
  - Compound scaling (depth/width/resolution)
  ↓
Global Average Pooling
  ↓
Linear Projection (1280 → 2048)
  ↓
2048-dim embedding
```

**Key Features**:
- **EfficientNet-B1**: ImageNet pretrained encoder
- **Compound Scaling**: Balances depth, width, and resolution
- **SE Attention**: Built-in Squeeze-and-Excitation blocks
- **Global Pooling**: Handles variable-length inputs
- **Same Training Setup**: Identical to best V1 (k-way=15, PCEN, CSV negatives)

**Strengths**:
- ✅ ImageNet pretraining for better initialization
- ✅ Parameter efficient (compound scaling)
- ✅ Built-in attention mechanisms
- ✅ Fast training (~2-3 hours)
- ✅ Memory efficient (~3GB)

**Weaknesses**:
- ❌ More parameters (~8M)
- ❌ Domain mismatch (ImageNet → spectrograms)
- ❌ Requires input adaptation (1→3 channels)

→ **[V4 Architecture](V4-Architecture)** for detailed explanation

## Choosing an Architecture

### Use V1 If:
- 🎯 You need a **fast baseline**
- 🎯 You have **limited compute** resources
- 🎯 You want **quick experiments**
- 🎯 You prioritize **training speed**

**Example**:
```bash
g5 train v1 --exp-name quick_baseline
```

### Use V2 If:
- 🎯 You want **best performance**
- 🎯 You have **moderate compute** resources
- 🎯 You can train for **~50 epochs**
- 🎯 You want **attention mechanisms**

**Example**:
```bash
g5 train v2 --exp-name best_performance
```

### Use V3 If:
- 🎯 You're exploring **transformer approaches**
- 🎯 You have **strong compute** resources
- 🎯 You want **interpretable attention**
- 🎯 You need **variable-length** input support

**Example**:
```bash
g5 train v3 --exp-name transformer_exp
```

### Use V4 If:
- 🎯 You want **pretrained encoder** benefits
- 🎯 You have **moderate compute** resources (8GB GPU)
- 🎯 You want **parameter efficiency**
- 🎯 You prefer **V1's training setup** with better encoder

**Example**:
```bash
g5 train v4 --exp-name efficientnet_exp
```

**Note**: V4 outputs (checkpoints, MLflow runs) are stored in `/data/msc-proj/weights/` directory.

## Performance Comparison

### Expected Metrics

Based on typical training runs:

| Metric | V1 | V2 | V3 | V4 |
|--------|----|----|-----|-----|
| **Validation F1** | ~45-50% | ~40-45% | ~35-40% | Target: >48.925% |
| **Training Stability** | High | Medium | Medium | High |
| **Convergence Speed** | Fast (200 epochs) | Fast (50 epochs) | Slow (50+ epochs) | Fast (200 epochs) |
| **Memory Usage** | Low (~2GB) | Medium (~4GB) | High (~6GB) | Medium (~3GB) |

**Note**: These are approximate values on our dataset subset. Actual performance depends on hyperparameters and training configuration. V4 uses same training setup as best V1 (k-way=15, PCEN, CSV negatives).

### Training Time Comparison

On a typical GPU (e.g., NVIDIA RTX 3070, 8GB):

```
V1: ~3-4 hours  (200 epochs × 2000 episodes)
V2: ~4-5 hours  (50 epochs × 2000 episodes)
V3: ~5-6 hours  (50 epochs × 2000 episodes)
V4: ~2-3 hours  (200 epochs × 2000 episodes)
```

## Architectural Design Patterns

### Pattern 1: Residual Connections

All architectures use residual connections for better gradient flow:

```python
# V1 & V2: Residual blocks
out = layer(x)
out = out + residual  # Skip connection

# V3: Transformer residual
out = x + attention(norm(x))
out = out + ffn(norm(out))
```

### Pattern 2: Attention Mechanisms

**V2 Channel Attention**:
```python
# Squeeze: Global pooling → (B, C)
avg_pool = AdaptiveAvgPool2d(1)
max_pool = AdaptiveMaxPool2d(1)

# Excitation: Learn channel weights
attention = sigmoid(fc(avg_pool) + fc(max_pool))

# Apply
out = x * attention
```

**V2 Temporal Attention**:
```python
# Pool over frequency → (B, C, T)
pooled = x.mean(dim=2)

# Compute temporal weights
attn_weights = conv1d(pooled)

# Apply
out = x * attn_weights
```

**V3 Multi-Head Self-Attention**:
```python
# Standard transformer attention
Q, K, V = x @ W_q, x @ W_k, x @ W_v
attention = softmax(Q @ K^T / sqrt(d_k))
out = attention @ V
```

### Pattern 3: Embedding Normalization

**V1**: Raw embeddings (no normalization)

**V2**: L2 normalization
```python
x = F.normalize(x, p=2, dim=-1)
```

**V3**: Layer normalization in transformer
```python
x = LayerNorm(x)
```

## Distance Metrics

### Euclidean Distance (V1, V3)

```python
def euclidean_dist(x, y):
    # Squared Euclidean distance
    # x: (Nq, D), y: (Nc, D)
    # Returns: (Nq, Nc)
    x_exp = x.unsqueeze(1)  # (Nq, 1, D)
    y_exp = y.unsqueeze(0)  # (1, Nc, D)
    return ((x_exp - y_exp) ** 2).sum(dim=2)
```

**Properties**:
- Fixed metric (no learnable parameters)
- Sensitive to embedding scale
- Standard for prototypical networks

### Cosine Distance (Optional)

```python
def cosine_dist(x, y):
    # 1 - cosine similarity
    x_norm = F.normalize(x, dim=-1)
    y_norm = F.normalize(y, dim=-1)
    sim = x_norm @ y_norm.t()
    return 1.0 - sim
```

**Properties**:
- Scale-invariant
- Measures angular distance
- Can be enabled via config

### Learnable Distance (V2)

```python
class LearnableDistanceMetric(nn.Module):
    def __init__(self, emb_dim):
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, query, proto):
        # Concatenate query and prototype
        combined = torch.cat([query, proto], dim=-1)
        return self.mlp(combined)
```

**Properties**:
- Learns task-specific similarity
- More flexible than fixed metrics
- Requires more training data

## Memory and Compute Requirements

### GPU Memory Usage

**V1**:
- Model: ~0.5M params → ~2MB
- Batch (k=10, n=5, q=5): 100 spectrograms → ~50MB
- Activations: ~500MB
- **Total**: ~2GB VRAM

**V2**:
- Model: ~3M params → ~12MB
- Batch: Same as V1
- Activations: ~1.5GB (attention maps)
- **Total**: ~4GB VRAM

**V3**:
- Model: ~5M params → ~20MB
- Batch: Same as V1
- Activations: ~3GB (transformer)
- **Total**: ~6GB VRAM

**V4**:
- Model: ~8M params → ~32MB (pretrained EfficientNet-B1)
- Batch: Same as V1 (k=15, n=5, q=5): 150 spectrograms → ~75MB
- Activations: ~1.5GB (EfficientNet feature maps)
- **Total**: ~3GB VRAM

### CPU Requirements

- **Workers**: 4-8 (for data loading)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: ~50GB for pre-computed features

## Configuration Examples

### V1 Configuration

```yaml
arch:
  name: v1
  model:
    embedding_dim: 2048
    distance: euclidean
    dropout: 0.1
    non_linearity: leaky_relu
  training:
    max_epochs: 200
    learning_rate: 0.001
    scheduler: step
```

### V2 Configuration

```yaml
arch:
  name: v2
  model:
    embedding_dim: 1024
    distance: learnable
    channels: [64, 128, 256, 512]
    dropout: 0.1
  training:
    max_epochs: 50
    learning_rate: 0.001
    scheduler: cosine
  augmentation:
    enabled: true
    spec_augment:
      time_mask_pct: 0.15
      freq_mask_pct: 0.15
```

### V3 Configuration

```yaml
arch:
  name: v3
  model:
    embed_dim: 384
    depth: 6
    num_heads: 6
    patch_size: [8, 2]
    pooling: cls
  training:
    max_epochs: 50
    learning_rate: 0.0005
    warmup_epochs: 5
```

### V4 Configuration

```yaml
arch:
  name: v4
  model:
    encoder_model_name: efficientnet-b1
    embedding_dim: 2048
    distance: euclidean
    pretrained: true
    dropout: 0.1
  training:
    max_epochs: 200
    learning_rate: 0.001
    scheduler: step
```

## Implementation Files

### Code Locations

| Architecture | Files |
|-------------|-------|
| **V1** | [archs/v1/arch.py](../archs/v1/arch.py)<br>[archs/v1/lightning_module.py](../archs/v1/lightning_module.py)<br>[conf/arch/v1.yaml](../conf/arch/v1.yaml) |
| **V2** | [archs/v2/arch.py](../archs/v2/arch.py)<br>[archs/v2/lightning_module.py](../archs/v2/lightning_module.py)<br>[archs/v2/augmentation.py](../archs/v2/augmentation.py)<br>[conf/arch/v2.yaml](../conf/arch/v2.yaml) |
| **V3** | [archs/v3/arch.py](../archs/v3/arch.py)<br>[archs/v3/lightning_module.py](../archs/v3/lightning_module.py)<br>[conf/arch/v3.yaml](../conf/arch/v3.yaml) |
| **V4** | [archs/v4/arch.py](../archs/v4/arch.py)<br>[archs/v4/lightning_module.py](../archs/v4/lightning_module.py)<br>[conf/arch/v4.yaml](../conf/arch/v4.yaml) |

## Related Pages

- **[V1 Architecture](V1-Architecture)** - Detailed V1 explanation
- **[V2 Architecture](V2-Architecture)** - Detailed V2 explanation
- **[V3 Architecture](V3-Architecture)** - Detailed V3 explanation
- **[V4 Architecture](V4-Architecture)** - Detailed V4 explanation
- **[Training Guide](Training-Guide)** - How to train each architecture
- **[Configuration](Configuration)** - Config parameters
- **[Results](Results)** - Performance comparison

---

*Choose the architecture that best fits your compute resources and performance requirements. V1 is a solid baseline, V2 offers best performance, V3 explores transformer approaches, and V4 leverages EfficientNet pretraining.*
