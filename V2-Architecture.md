# V2 Architecture

V2 is an enhanced prototypical network with ResNet encoder, attention mechanisms, learnable distance metric, and data augmentation.

## Overview

**Purpose**: Best-performing architecture with adaptive attention and learned similarity

**Key Improvements over V1**:
1. **Deeper ResNet** encoder (4 blocks vs 3)
2. **Channel Attention** (Squeeze-and-Excitation)
3. **Temporal Attention** (focus on important time frames)
4. **Learnable Distance Metric** (MLP instead of fixed Euclidean)
5. **Dual Pooling** (GAP + GMP for richer representations)
6. **Data Augmentation** (SpecAugment + Gaussian noise)
7. **Cosine Annealing** scheduler (vs StepLR)
8. **Fewer Epochs** (50 vs 200, faster convergence)

## Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                       V2 PROTONET ARCHITECTURE                       │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Input: (B, 128, T)                                                 │
│    Log-mel or PCEN spectrogram                                      │
│    ↓                                                                 │
│  ┌────────────────────────────────────────────────┐                 │
│  │         DATA AUGMENTATION (V2 only)            │                 │
│  ├────────────────────────────────────────────────┤                 │
│  │  SpecAugment:                                  │                 │
│  │    - Time Masking (15%, 2 masks)               │                 │
│  │    - Frequency Masking (15%, 2 masks)          │                 │
│  │  Gaussian Noise (σ=0.01, p=0.3)                │                 │
│  └────────────────────────────────────────────────┘                 │
│    ↓                                                                 │
│  Reshape: (B, 1, 128, T)                                            │
│    ↓                                                                 │
│  ┌────────────────────────────────────────────────┐                 │
│  │       RESNET ATTENTION ENCODER                 │                 │
│  ├────────────────────────────────────────────────┤                 │
│  │                                                │                 │
│  │  Conv3x3(1 → 64) + BN + ReLU                   │                 │
│  │    ↓                                            │                 │
│  │  ┌──────────────────────────────────┐          │                 │
│  │  │  ResNetBlock 1 (64 → 64)         │          │                 │
│  │  │    Conv3x3 + BN + ReLU           │          │                 │
│  │  │    Conv3x3 + BN                  │          │                 │
│  │  │    ChannelAttention              │          │                 │
│  │  │    + Skip → ReLU                 │          │                 │
│  │  └──────────────────────────────────┘          │                 │
│  │    Output: (B, 64, 128, T)                     │                 │
│  │    ↓                                            │                 │
│  │  ┌──────────────────────────────────┐          │                 │
│  │  │  ResNetBlock 2 (64 → 128)        │          │                 │
│  │  │    Conv3x3(stride=2) + BN + ReLU │          │                 │
│  │  │    Conv3x3 + BN                  │          │                 │
│  │  │    ChannelAttention              │          │                 │
│  │  │    + Skip(1x1 conv) → ReLU       │          │                 │
│  │  └──────────────────────────────────┘          │                 │
│  │    Output: (B, 128, 64, T/2)                   │                 │
│  │    ↓                                            │                 │
│  │  ┌──────────────────────────────────┐          │                 │
│  │  │  ResNetBlock 3 (128 → 256)       │          │                 │
│  │  │    Conv3x3(stride=2) + BN + ReLU │          │                 │
│  │  │    Conv3x3 + BN                  │          │                 │
│  │  │    ChannelAttention              │          │                 │
│  │  │    + Skip(1x1 conv) → ReLU       │          │                 │
│  │  └──────────────────────────────────┘          │                 │
│  │    Output: (B, 256, 32, T/4)                   │                 │
│  │    ↓                                            │                 │
│  │  ┌──────────────────────────────────┐          │                 │
│  │  │  ResNetBlock 4 (256 → 512)       │          │                 │
│  │  │    Conv3x3(stride=2) + BN + ReLU │          │                 │
│  │  │    Conv3x3 + BN                  │          │                 │
│  │  │    ChannelAttention              │          │                 │
│  │  │    + Skip(1x1 conv) → ReLU       │          │                 │
│  │  └──────────────────────────────────┘          │                 │
│  │    Output: (B, 512, 16, T/8)                   │                 │
│  │    ↓                                            │                 │
│  │  ┌──────────────────────────────────┐          │                 │
│  │  │   TEMPORAL ATTENTION              │          │                 │
│  │  │  (Focus on important time frames) │          │                 │
│  │  │    GlobalAvgPool(freq) → (B,512,T/8)│         │                 │
│  │  │    Conv1D → Attention weights     │          │                 │
│  │  │    Apply to features              │          │                 │
│  │  └──────────────────────────────────┘          │                 │
│  │    ↓                                            │                 │
│  │  ┌──────────────────────────────────┐          │                 │
│  │  │      DUAL POOLING                 │          │                 │
│  │  │   GAP: (B,512,16,T/8) → (B,512)   │          │                 │
│  │  │   GMP: (B,512,16,T/8) → (B,512)   │          │                 │
│  │  │   Concat → (B, 1024)              │          │                 │
│  │  └──────────────────────────────────┘          │                 │
│  │    ↓                                            │                 │
│  │  Dropout(0.1) + FC(1024 → 1024)                │                 │
│  │    ↓                                            │                 │
│  │  L2 Normalize → (B, 1024)                      │                 │
│  │                                                │                 │
│  └────────────────────────────────────────────────┘                 │
│    ↓                                                                 │
│  Embedding: (B, 1024)                                               │
│    ↓                                                                 │
│  ┌────────────────────────────────────────────────┐                 │
│  │    LEARNABLE DISTANCE METRIC (V2 only)        │                 │
│  ├────────────────────────────────────────────────┤                 │
│  │                                                │                 │
│  │  Support Embeddings: (Ns, 1024)                │                 │
│  │    ↓                                            │                 │
│  │  Compute Prototypes (mean per class):          │                 │
│  │    Prototype_c = mean(emb_support_c)           │                 │
│  │    ↓                                            │                 │
│  │  Prototypes: (Nc, 1024)                        │                 │
│  │    ↓                                            │                 │
│  │  Query Embeddings: (Nq, 1024)                  │                 │
│  │    ↓                                            │                 │
│  │  For each query-prototype pair:                │                 │
│  │    Concat: [query, proto] → (2048,)            │                 │
│  │    MLP:                                        │                 │
│  │      FC(2048 → 512) + ReLU + Dropout           │                 │
│  │      FC(512 → 256) + ReLU + Dropout            │                 │
│  │      FC(256 → 1)  → distance                   │                 │
│  │    ↓                                            │                 │
│  │  Distances: (Nq, Nc)                           │                 │
│  │    ↓                                            │                 │
│  │  Logits = -Distances                           │                 │
│  │    ↓                                            │                 │
│  │  Cross-Entropy Loss                            │                 │
│  │                                                │                 │
│  └────────────────────────────────────────────────┘                 │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

## Key Components

### 1. Data Augmentation

V2 includes comprehensive augmentation to improve generalization:

#### SpecAugment

Masks regions of the spectrogram during training:

```python
class SpecAugment(nn.Module):
    """
    SpecAugment: Time and frequency masking for audio.

    Based on: Park et al., 2019 - "SpecAugment: A Simple Data Augmentation
    Method for Automatic Speech Recognition"

    Default Configuration:
        - Time masking: 15% of time dimension, 2 masks
        - Frequency masking: 15% of frequency dimension, 2 masks
    """

    def __init__(self, time_mask_pct=0.15, freq_mask_pct=0.15,
                 num_time_masks=2, num_freq_masks=2):
        super().__init__()
        self.time_masking = TimeMasking(time_mask_pct, num_time_masks)
        self.freq_masking = FrequencyMasking(freq_mask_pct, num_freq_masks)

    def forward(self, spec):
        spec = self.time_masking(spec)   # Mask time regions
        spec = self.freq_masking(spec)   # Mask frequency bands
        return spec
```

**Example**:
```
Original Spectrogram:
███████████████
███████████████
███████████████
███████████████

After SpecAugment:
███░░░██░░░████  ← Time masks
███████████████
░░░████████████  ← Frequency mask
███████████████
```

**Benefits**:
- Forces model to focus on remaining features
- Prevents overfitting to specific frequencies/times
- Improves robustness to noise and missing data

#### Gaussian Noise

Adds random noise to simulate recording variations:

```python
class RandomGaussianNoise(nn.Module):
    """
    Add Gaussian noise to spectrograms.

    Args:
        noise_std: Standard deviation (0.01 default)
        prob: Probability of applying (0.3 = 30%)
    """

    def forward(self, spec):
        if not self.training or random.random() > self.prob:
            return spec

        noise = torch.randn_like(spec) * self.noise_std
        return spec + noise
```

**Benefits**:
- Simulates real-world recording variations
- Improves robustness to background noise
- Regularization effect

### 2. Channel Attention (Squeeze-and-Excitation)

Learns to emphasize important frequency bands:

```python
class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation mechanism for channel attention.

    Architecture:
        Input (B, C, H, W)
         ↓
        GlobalAvgPool + GlobalMaxPool → (B, C)
         ↓
        FC(C → C/16) + ReLU  (Squeeze)
         ↓
        FC(C/16 → C)  (Excitation)
         ↓
        Sigmoid → Attention weights (B, C, 1, 1)
         ↓
        Multiply with input
    """

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Shared MLP
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()

        # Squeeze: Global pooling
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))

        # Excitation: Combine and apply
        attention = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attention.expand_as(x)
```

**How it works**:
1. **Squeeze**: Pool spatial dimensions → channel descriptor
2. **Excitation**: Learn channel importance via MLP
3. **Scale**: Multiply original features by learned weights

**Example Attention Weights**:
```
Channel 0 (Low freq):    0.3  (low importance)
Channel 32 (Mid freq):   0.9  (high importance) ← Bird call frequencies
Channel 64 (High freq):  0.2  (low importance)
```

### 3. Temporal Attention

Focuses on important time frames:

```python
class TemporalAttention(nn.Module):
    """
    Temporal attention over time dimension.

    Architecture:
        Input (B, C, H, W) where W = time
         ↓
        GlobalAvgPool(freq) → (B, C, W)
         ↓
        Conv1D(C → C/8) + ReLU
         ↓
        Conv1D(C/8 → C) + Sigmoid
         ↓
        Attention weights (B, C, 1, W)
         ↓
        Multiply with input
    """

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, channels // 8, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(channels // 8, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape

        # Pool over frequency → (B, C, W)
        pooled = x.mean(dim=2)

        # Compute temporal weights
        attn_weights = self.conv(pooled)  # (B, C, W)

        # Reshape and apply: (B, C, 1, W)
        attn_weights = attn_weights.unsqueeze(2)
        return x * attn_weights
```

**Visualization**:
```
Time:      0.0s   0.1s   0.2s   0.3s   0.4s
Attention: 0.2    0.9    0.8    0.3    0.2
           ───    ███    ███    ───    ───
                   ↑      ↑
              Important time frames (vocalization)
```

### 4. ResNetBlock

Enhanced residual block with channel attention:

```python
class ResNetBlock(nn.Module):
    """
    Residual block with batch norm, dropout, and channel attention.

    Architecture:
        Input
         ↓
        Conv3x3(stride) + BN + ReLU + Dropout
         ↓
        Conv3x3 + BN
         ↓
        ChannelAttention
         ↓
        + Skip Connection
         ↓
        ReLU
    """

    def __init__(self, in_channels, out_channels, stride=1, dropout=0.1):
        super().__init__()

        # Main path
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout)

        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Skip connection (if dimensions change)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        # Channel attention
        self.channel_attention = ChannelAttention(out_channels)

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Apply channel attention
        out = self.channel_attention(out)

        # Add skip connection
        out += identity
        out = self.relu(out)

        return out
```

### 5. Dual Pooling

Combines Global Average Pooling (GAP) and Global Max Pooling (GMP):

```python
# Dual pooling for richer representations
gap = nn.AdaptiveAvgPool2d((1, 1))(x).flatten(1)  # (B, 512)
gmp = nn.AdaptiveMaxPool2d((1, 1))(x).flatten(1)  # (B, 512)
pooled = torch.cat([gap, gmp], dim=1)             # (B, 1024)
```

**Benefits**:
- **GAP**: Captures average activation (overall presence)
- **GMP**: Captures peak activation (salient features)
- **Concat**: Combines both perspectives for richer representation

### 6. Learnable Distance Metric

MLP learns task-specific similarity instead of fixed Euclidean distance:

```python
class LearnableDistanceMetric(nn.Module):
    """
    Learn distance metric via MLP.

    Architecture:
        [query, prototype] → Concat (2048)
         ↓
        FC(2048 → 512) + ReLU + Dropout(0.1)
         ↓
        FC(512 → 256) + ReLU + Dropout(0.1)
         ↓
        FC(256 → 1) → distance
    """

    def __init__(self, emb_dim=1024):
        super().__init__()
        self.distance_net = nn.Sequential(
            nn.Linear(emb_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )

    def forward(self, query_emb, proto_emb):
        """
        Compute distance for all query-prototype pairs.

        Args:
            query_emb: (Nq, D)
            proto_emb: (Nc, D)

        Returns:
            distances: (Nq, Nc)
        """
        Nq, D = query_emb.shape
        Nc, _ = proto_emb.shape

        # Expand for pairwise computation
        query_exp = query_emb.unsqueeze(1).expand(Nq, Nc, D)
        proto_exp = proto_emb.unsqueeze(0).expand(Nq, Nc, D)

        # Concatenate and compute distance
        combined = torch.cat([query_exp, proto_exp], dim=2)  # (Nq, Nc, 2D)
        distances = self.distance_net(combined).squeeze(2)   # (Nq, Nc)

        return distances
```

**Advantages over Fixed Euclidean**:
- Learns what differences matter for classification
- Can capture non-linear similarity relationships
- Adapts to specific acoustic features

**Example Learned Distance**:
```
Fixed Euclidean:  ||q - p||² = 0.5  (raw L2 distance)
Learned Distance: MLP(q, p)  = 0.1  (learned to ignore irrelevant differences)
```

## Training Configuration

### Default Hyperparameters

From [conf/arch/v2.yaml](../conf/arch/v2.yaml):

```yaml
arch:
  name: v2

  model:
    encoder_type: resnet_attention
    embedding_dim: 1024           # Smaller than V1 (2048)
    distance: learnable           # MLP-based distance
    channels: [64, 128, 256, 512] # Progressive channel increase
    dropout: 0.1

    attention:
      channel_attention: true
      temporal_attention: true

  training:
    max_epochs: 50                # Fewer than V1 (200)
    learning_rate: 0.001
    weight_decay: 1e-4
    optimizer: adamw
    scheduler: cosine             # Cosine annealing (vs StepLR)
    gradient_clip_val: 1.0        # Gradient clipping

  augmentation:
    enabled: true
    spec_augment:
      time_mask_pct: 0.15
      freq_mask_pct: 0.15
      n_time_masks: 2
      n_freq_masks: 2
    gaussian_noise:
      enabled: true
      std: 0.01
      prob: 0.3
```

### Learning Rate Schedule

**Scheduler**: CosineAnnealingLR

```
LR
^
|  *
|   \
|    \
|     \
|      \____
+--------------> Epoch
0   10  20  30  40  50

Initial LR: 0.001
Final LR:   ~0.0001 (10% of initial)
```

**Formula**:
$$
\eta_t = \eta_{\text{min}} + \frac{1}{2}(\eta_{\text{max}} - \eta_{\text{min}})\left(1 + \cos\left(\frac{t}{T_{\text{max}}}\pi\right)\right)
$$

### Episode Configuration

Same as V1:
```yaml
train_param:
  k_way: 10
  n_shot: 5
  n_query: 5
  num_episodes: 2000
```

## Model Statistics

### Parameters

```python
Total Parameters: ~3M

Breakdown:
  ResNet Encoder: ~2.5M
    - Layer1-4: ~2M
    - Dual pooling FC: ~500k
  Attention Modules: ~200k
    - Channel attention: ~100k
    - Temporal attention: ~100k
  Distance Metric: ~300k
    - MLP layers: ~300k
```

### Memory Requirements

**Training**:
- Model: ~12MB
- Batch (100 samples): ~50MB
- Gradients: ~12MB
- Activations: ~1.5GB (attention maps)
- **Total**: ~4GB VRAM

**Inference**:
- Model: ~12MB
- Single sample: ~1MB
- **Total**: ~20MB

## Training Process

### Augmentation Pipeline

```python
def forward(self, x):
    # x: (B, 1, 128, T)

    # 1. SpecAugment (time + frequency masking)
    x = spec_augment(x)

    # 2. Gaussian noise (30% probability)
    if random.random() < 0.3:
        x = x + torch.randn_like(x) * 0.01

    # 3. Encode
    x = encoder(x)

    return x
```

### Attention Visualization

During training, attention weights can be visualized:

**Channel Attention** (which frequencies are important):
```
Frequency Bands:
Low (0-2kHz):    ████░░░░ (0.4) - Background noise
Mid (2-6kHz):    ████████ (0.9) - Bird vocalizations
High (6-11kHz):  ███░░░░░ (0.3) - Less important
```

**Temporal Attention** (which time frames are important):
```
Time:
0.0-0.1s: ██░░░░░░ (0.2) - Silence
0.1-0.2s: ████████ (0.9) - Call onset
0.2-0.3s: ███████░ (0.7) - Call continuation
0.3-0.4s: ██░░░░░░ (0.2) - Silence
```

## Comparison with V1

| Aspect | V1 | V2 |
|--------|----|----|
| **Architecture** | Simple ResNet | ResNet + Attention |
| **Embedding Dim** | 2048 | 1024 |
| **Distance** | Fixed Euclidean | Learnable MLP |
| **Attention** | None | Channel + Temporal |
| **Pooling** | AdaptiveAvgPool | Dual (GAP + GMP) |
| **Augmentation** | None | SpecAugment + Noise |
| **Parameters** | ~0.5M | ~3M |
| **Epochs** | 200 | 50 |
| **Scheduler** | StepLR | CosineAnnealing |
| **Training Time** | ~3-4h | ~4-5h |
| **Performance** | Baseline | Best |

## Strengths and Weaknesses

### Strengths

✅ **Best Performance**
- Highest validation F1 score
- Learnable distance adapts to task
- Attention focuses on relevant features

✅ **Adaptive Mechanisms**
- Channel attention emphasizes important frequencies
- Temporal attention focuses on key time frames
- Learns what similarity means for audio

✅ **Robust**
- SpecAugment prevents overfitting
- Gaussian noise handles recording variations
- Dual pooling captures multiple perspectives

✅ **Faster Convergence**
- Reaches good performance in 50 epochs (vs 200 for V1)
- Cosine annealing provides smooth LR decay
- Attention guides learning

### Weaknesses

❌ **More Complex**
- 6× more parameters than V1
- Longer training time (~4-5h vs ~3-4h)
- Harder to debug

❌ **Memory Intensive**
- ~4GB VRAM (vs ~2GB for V1)
- Attention maps require extra memory
- May not fit on smaller GPUs

❌ **Requires More Data**
- Augmentation helps, but still benefits from more examples
- Learnable distance can overfit with limited data

## Usage Examples

### Basic Training

```bash
# Train V2 with default settings
g5 train v2 --exp-name v2_baseline
```

### Custom Augmentation

```bash
# Train with stronger augmentation
g5 train v2 --exp-name v2_strong_aug \
    arch.augmentation.spec_augment.time_mask_pct=0.2 \
    arch.augmentation.spec_augment.freq_mask_pct=0.2
```

### Disable Augmentation

```bash
# Train without augmentation (for debugging)
g5 train v2 --exp-name v2_no_aug \
    arch.augmentation.enabled=false
```

### Use Euclidean Distance

```bash
# Train with fixed Euclidean distance (like V1)
g5 train v2 --exp-name v2_euclidean \
    arch.model.distance=euclidean
```

### Adjust Channels

```bash
# Train with smaller model (fewer channels)
g5 train v2 --exp-name v2_small \
    arch.model.channels=[32,64,128,256]
```

## Implementation Files

**Main Architecture**:
- [archs/v2/arch.py:28-68](../archs/v2/arch.py#L28-L68) - ChannelAttention
- [archs/v2/arch.py:70-141](../archs/v2/arch.py#L70-L141) - ResNetBlock
- [archs/v2/arch.py:143-188](../archs/v2/arch.py#L143-L188) - TemporalAttention
- [archs/v2/arch.py:190-290](../archs/v2/arch.py#L190-L290) - ResNetAttentionEncoder
- [archs/v2/arch.py:292-339](../archs/v2/arch.py#L292-L339) - LearnableDistanceMetric
- [archs/v2/arch.py:341-495](../archs/v2/arch.py#L341-L495) - ProtoNetV2

**Augmentation**:
- [archs/v2/augmentation.py:19-122](../archs/v2/augmentation.py#L19-L122) - SpecAugment
- [archs/v2/augmentation.py:175-196](../archs/v2/augmentation.py#L175-L196) - RandomGaussianNoise
- [archs/v2/augmentation.py:198-266](../archs/v2/augmentation.py#L198-L266) - BioacousticAugmentation

**Training Logic**:
- [archs/v2/lightning_module.py](../archs/v2/lightning_module.py) - PyTorch Lightning module

**Configuration**:
- [conf/arch/v2.yaml](../conf/arch/v2.yaml) - Default hyperparameters

## Related Pages

- **[Architecture Overview](Architecture-Overview)** - Compare all architectures
- **[V1 Architecture](V1-Architecture)** - Baseline architecture
- **[V3 Architecture](V3-Architecture)** - Transformer architecture
- **[Training Guide](Training-Guide)** - How to train V2
- **[Configuration](Configuration)** - Config parameters

---

*V2 provides the best performance through attention mechanisms, learnable distance, and data augmentation, making it the recommended choice for achieving optimal results.*
