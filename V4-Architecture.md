# V4 Architecture

V4 is a prototypical network with EfficientNet-B1 encoder, replacing the ResNet encoder from V1 while keeping all other training configurations identical to the best-performing V1 setup.

## Overview

**Purpose**: Leverage EfficientNet's compound scaling and ImageNet pretraining for better feature extraction while maintaining V1's proven training setup

**Key Characteristics**:
- EfficientNet-B1 encoder (ImageNet pretrained)
- Fixed Euclidean distance metric (same as V1)
- 2048-dimensional embeddings (same as V1)
- Built-in Squeeze-and-Excitation attention (via EfficientNet)
- No additional attention mechanisms
- No data augmentation (same as V1)
- Same training configuration as best V1: k-way=15, PCEN features, CSV negative segments, F-measure monitoring

**Training Setup** (identical to best V1):
- **k-way**: 15 classes per episode
- **Distance**: Euclidean
- **Features**: PCEN (Per-Channel Energy Normalization)
- **Negative segments**: CSV annotations
- **Monitor**: F-measure on validation set
- **Training time**: ~2-3 hours (fits within 3-4 hour constraint)

**Output Location**: All training outputs (MLflow runs, checkpoints, validation evaluations) for V4 are stored in `/data/msc-proj/weights/` directory.

## Architecture Diagram

```
┌──────────────────────────────────────────────────────────────┐
│                    V4 PROTONET ARCHITECTURE                  │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  Input: (B, T, 128)                                         │
│    PCEN spectrogram (variable time length)                  │
│    ↓                                                         │
│  Reshape: (B, 1, T, 128)                                    │
│    Add channel dimension                                    │
│    ↓                                                         │
│  Replicate to 3 channels: (B, 3, T, 128)                   │
│    EfficientNet expects RGB input                          │
│    ↓                                                         │
│  ┌────────────────────────────────────────┐                 │
│  │    INPUT SIZE HANDLING                 │                 │
│  ├────────────────────────────────────────┤                 │
│  │  If input < 32×32:                     │                 │
│  │    - Pad or interpolate to min 32×32   │                 │
│  │    (Prevents kernel size errors)       │                 │
│  └────────────────────────────────────────┘                 │
│    ↓                                                         │
│  ┌────────────────────────────────────────┐                 │
│  │      EFFICIENTNET-B1 ENCODER            │                 │
│  ├────────────────────────────────────────┤                 │
│  │                                        │                 │
│  │  EfficientNet-B1 Backbone:            │                 │
│  │    - Mobile Inverted Bottleneck (MBConv)│                │
│  │    - Compound Scaling (depth/width/res)│                 │
│  │    - Squeeze-and-Excitation blocks     │                 │
│  │    - 7 stages with progressive scaling│                 │
│  │    ↓                                    │                 │
│  │  extract_features() → (B, 1280, H', W')│                 │
│  │    ↓                                    │                 │
│  │  Global Average Pooling:               │                 │
│  │    AdaptiveAvgPool2d(1, 1)            │                 │
│  │    → (B, 1280)                         │                 │
│  │    ↓                                    │                 │
│  │  Projection Head:                      │                 │
│  │    Dropout(0.1)                        │                 │
│  │    Linear(1280 → 2048)                 │                 │
│  │    → (B, 2048)                         │                 │
│  │                                        │                 │
│  └────────────────────────────────────────┘                 │
│    ↓                                                         │
│  Embedding: (B, 2048)                                       │
│    ↓                                                         │
│  ┌────────────────────────────────────────┐                 │
│  │     PROTOTYPICAL COMPUTATION           │                 │
│  ├────────────────────────────────────────┤                 │
│  │                                        │                 │
│  │  Support Embeddings: (Ns, 2048)        │                 │
│  │    ↓                                    │                 │
│  │  Compute Prototypes (mean per class):  │                 │
│  │    Prototype_c = mean(emb_support_c)   │                 │
│  │    ↓                                    │                 │
│  │  Prototypes: (Nc, 2048)                │                 │
│  │    ↓                                    │                 │
│  │  Query Embeddings: (Nq, 2048)          │                 │
│  │    ↓                                    │                 │
│  │  Euclidean Distance:                   │                 │
│  │    dist[i,j] = ||query[i] - proto[j]||²│                 │
│  │    ↓                                    │                 │
│  │  Distances: (Nq, Nc)                   │                 │
│  │    ↓                                    │                 │
│  │  Logits = -Distances                   │                 │
│  │    ↓                                    │                 │
│  │  Cross-Entropy Loss                    │                 │
│  │                                        │                 │
│  └────────────────────────────────────────┘                 │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

## Model Components

### EfficientNetEncoder

The core encoder component that adapts EfficientNet-B1 for bioacoustic spectrograms:

```python
class EfficientNetEncoder(nn.Module):
    """
    EfficientNet-B1 encoder for bioacoustic spectrograms.
    
    Adapts EfficientNet to work with variable-length spectrograms (time × frequency).
    Uses global pooling to handle variable time dimensions.
    
    Args:
        embedding_dim: Output embedding dimension (default: 2048)
        model_name: EfficientNet model variant (default: 'efficientnet-b1')
        pretrained: Whether to use ImageNet pretrained weights (default: True)
        dropout: Dropout rate for final projection (default: 0.1)
    """

    def __init__(
        self,
        embedding_dim: int = 2048,
        model_name: str = "efficientnet-b1",
        pretrained: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        
        # Load pretrained EfficientNet
        self.backbone = EfficientNet.from_pretrained(model_name) if pretrained else EfficientNet.from_name(model_name)
        
        # Get the feature dimension from EfficientNet
        # EfficientNet-B1 outputs 1280 features after global pooling
        backbone_dim = self.backbone._fc.in_features
        
        # Remove the classification head
        self.backbone._fc = nn.Identity()
        
        # Projection head to desired embedding dimension
        self.projection = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(backbone_dim, embedding_dim),
        )
        
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through EfficientNet encoder.
        
        Args:
            x: Input spectrogram (B, T, n_mels) where B=batch, T=time, n_mels=128
            
        Returns:
            embeddings: (B, embedding_dim)
        """
        # Reshape from (B, T, n_mels) to (B, 1, T, n_mels) for 2D conv
        num_samples, seq_len, mel_bins = x.shape
        x = x.view(-1, 1, seq_len, mel_bins)
        
        # EfficientNet expects 3 channels, so we replicate the single channel
        x = x.repeat(1, 3, 1, 1)
        
        # Handle small inputs (pad or interpolate to minimum 32×32)
        min_h, min_w = 32, 32
        _, _, h, w = x.shape
        
        if h < min_h or w < min_w:
            pad_h = max(0, min_h - h)
            pad_w = max(0, min_w - w)
            
            if (pad_h > 0 and pad_h >= h) or (pad_w > 0 and pad_w >= w):
                # Input too small for padding, use interpolation
                new_h = max(h, min_h)
                new_w = max(w, min_w)
                x = F.interpolate(x, size=(new_h, new_w), mode='bilinear', align_corners=False)
            else:
                # Use constant padding
                pad_left = pad_w // 2
                pad_right = pad_w - pad_left
                pad_top = pad_h // 2
                pad_bottom = pad_h - pad_top
                x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)
        
        # Forward through EfficientNet backbone
        features = self.backbone.extract_features(x)
        
        # Global average pooling over spatial dimensions
        features = F.adaptive_avg_pool2d(features, (1, 1))
        features = features.view(features.size(0), -1)
        
        # Project to desired embedding dimension
        embeddings = self.projection(features)
        
        return embeddings
```

**Key Features**:

1. **ImageNet Pretrained Weights**: EfficientNet-B1 is pretrained on ImageNet, providing better initialization than training from scratch
2. **Compound Scaling**: EfficientNet uses compound scaling to balance depth, width, and resolution simultaneously
3. **Mobile Inverted Bottleneck (MBConv)**: More efficient than standard ResNet blocks, using depthwise separable convolutions
4. **Squeeze-and-Excitation**: Built-in channel attention mechanism in each MBConv block
5. **Global Pooling**: Handles variable-length spectrograms automatically via adaptive average pooling
6. **Input Adaptation**: Replicates single-channel spectrograms to 3 channels (RGB) for EfficientNet compatibility
7. **Small Input Handling**: Pads or interpolates inputs smaller than 32×32 to prevent kernel size errors

### EfficientNet-B1 Architecture Details

EfficientNet-B1 consists of 7 stages:

| Stage | Operator | Resolution | Channels | Layers |
|-------|----------|------------|----------|--------|
| 1 | Conv3x3 | 224×224 | 32 | 1 |
| 2 | MBConv1 | 112×112 | 16 | 1 |
| 3 | MBConv6 | 112×112 | 24 | 2 |
| 4 | MBConv6 | 56×56 | 40 | 2 |
| 5 | MBConv6 | 28×28 | 80 | 3 |
| 6 | MBConv6 | 14×14 | 112 | 3 |
| 7 | MBConv6 | 7×7 | 192 | 4 |
| 8 | MBConv6 | 7×7 | 320 | 1 |
| 9 | Conv1x1 + Pooling | 7×7 | 1280 | 1 |

**MBConv Block Structure**:
```
Input (B, C, H, W)
  ↓
1×1 Conv (expand channels) → (B, C×6, H, W)
  ↓
3×3 Depthwise Conv → (B, C×6, H, W)
  ↓
Squeeze-and-Excitation → (B, C×6, H, W)
  ↓
1×1 Conv (project channels) → (B, C', H, W)
  ↓
+ Skip Connection (if stride=1 and C=C')
  ↓
Output (B, C', H, W)
```

**Squeeze-and-Excitation (SE) Block**:
```
Input (B, C, H, W)
  ↓
GlobalAvgPool → (B, C)
  ↓
FC(C → C/4) + ReLU
  ↓
FC(C/4 → C) + Sigmoid → (B, C, 1, 1)
  ↓
Multiply with input
```

### ProtoNetV4

The complete prototypical network (identical structure to V1):

```python
class ProtoNetV4(nn.Module):
    """
    Prototypical Network for few-shot classification with EfficientNet encoder.
    
    Forward pass:
        1. Encode support and query sets
        2. Compute class prototypes (mean of support embeddings)
        3. Compute distances from queries to prototypes
        4. Convert distances to logits (-distance)
        5. Cross-entropy loss
    """

    def __init__(
        self,
        emb_dim: int = 2048,
        distance: Union[str, Distance] = Distance.EUCLIDEAN,
        model_name: str = "efficientnet-b1",
        pretrained: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.encoder = EfficientNetEncoder(
            embedding_dim=emb_dim,
            model_name=model_name,
            pretrained=pretrained,
            dropout=dropout,
        )
        self.distance = distance

    def forward(self, support_x, support_y, query_x, query_y):
        """
        Run one few-shot episode.
        
        Args:
            support_x: (Ns, T, F) support spectrograms
            support_y: (Ns,) support labels
            query_x: (Nq, T, F) query spectrograms
            query_y: (Nq,) query labels
            
        Returns:
            loss: scalar cross-entropy loss
            logits: (Nq, Nc) classification logits
        """
        # Encode support and query
        emb_support = self.encoder(support_x)  # (Ns, 2048)
        emb_query = self.encoder(query_x)      # (Nq, 2048)
        
        # Compute prototypes
        prototypes, class_ids = self._compute_prototypes(emb_support, support_y)
        # prototypes: (Nc, 2048)
        
        # Compute distances
        dists = self.euclidean_dist(emb_query, prototypes)  # (Nq, Nc)
        
        # Logits = -distance (closer = higher logit)
        logits = -dists
        
        # Map query labels to [0, Nc-1]
        label_map = {int(c.item()): i for i, c in enumerate(class_ids)}
        mapped_query_y = torch.tensor(
            [label_map[int(l.item())] for l in query_y],
            dtype=torch.long,
            device=query_y.device
        )
        
        # Cross-entropy loss
        loss = F.cross_entropy(logits, mapped_query_y)
        
        return loss, logits
```

## Training Configuration

### Default Hyperparameters

From [conf/arch/v4.yaml](../conf/arch/v4.yaml):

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
    weight_decay: 1e-4
    optimizer: adamw
    scheduler: step
    scheduler_step_size: 10
    scheduler_gamma: 0.65
    load_weight_from: null
    gradient_clip_val: null

  augmentation:
    enabled: false
```

### Episode Configuration

Same as best V1 configuration:

```yaml
train_param:
  k_way: 15         # 15 classes per episode (best V1 setting)
  n_shot: 5         # 5 support examples per class
  n_query: 5        # 5 query examples per class
  num_episodes: 2000  # Episodes per epoch
```

**Episode Structure**:
- **Support Set**: 15 classes × 5 examples = 75 samples
- **Query Set**: 15 classes × 5 examples = 75 samples
- **Total per episode**: 150 samples

### Feature Configuration

V4 uses PCEN (Per-Channel Energy Normalization) features, same as best V1:

```yaml
features:
  feature_types: pcen
  embedding_dim: 2048
  n_mels: 128
  sr: 22050
```

### Negative Segment Configuration

V4 uses CSV annotations for negative segments, same as best V1:

```yaml
train_param:
  use_csv_neg_annotations: true  # Use CSV NEG annotations
```

### Learning Rate Schedule

**Scheduler**: StepLR with γ=0.65 (same as V1)

```
Epoch   Learning Rate
0-9     0.001
10-19   0.00065
20-29   0.000423
30-39   0.000275
...
```

## Model Statistics

### Parameters

```python
Total Parameters: ~8M (pretrained EfficientNet-B1)

Breakdown:
  EfficientNet-B1 Backbone: ~7.8M (pretrained, frozen initially)
    - MBConv blocks: ~7.5M
    - SE blocks: ~200k
    - Final conv: ~100k
  Projection Head: ~2.6M
    - Linear(1280 → 2048): ~2.6M
  Total Trainable: ~2.6M (if backbone frozen)
  Total Trainable: ~8M (if backbone fine-tuned)
```

**Note**: EfficientNet-B1 has ~7.8M pretrained parameters. The projection head adds ~2.6M parameters. If fine-tuning the entire model, all 8M parameters are trainable.

### Memory Requirements

**Training**:
- Model: ~32MB (EfficientNet-B1 weights)
- Batch (150 samples): ~75MB
- Gradients: ~32MB
- Activations: ~1.5GB (EfficientNet feature maps)
- **Total**: ~3GB VRAM

**Inference**:
- Model: ~32MB
- Single sample: ~2MB
- **Total**: ~35MB

### Computational Complexity

**FLOPs per forward pass** (approximate):

```
EfficientNet-B1: ~700M FLOPs per sample (for 128×86 input)
Projection Head: ~2.6M FLOPs

Total: ~700M FLOPs per sample
```

**Comparison**:
- V1: ~240M FLOPs
- V2: ~300M FLOPs
- V3: ~1.1B FLOPs
- V4: ~700M FLOPs (between V2 and V3)

## Training Process

### Step 1: Episode Sampling

```python
# Sample k_way=15 classes randomly
classes = random.sample(all_classes, k=15)

# For each class, sample n_shot=5 support + n_query=5 query
for cls in classes:
    support_samples = random.sample(class_data[cls], k=5)
    query_samples = random.sample(class_data[cls], k=5)
```

### Step 2: Forward Pass

```python
# Encode support and query
emb_support = encoder(support_x)  # (75, 2048)
emb_query = encoder(query_x)      # (75, 2048)

# Compute prototypes (mean per class)
prototypes = []
for c in range(15):
    proto_c = emb_support[c*5:(c+1)*5].mean(dim=0)  # (2048,)
    prototypes.append(proto_c)
prototypes = torch.stack(prototypes)  # (15, 2048)

# Compute distances
dists = euclidean_dist(emb_query, prototypes)  # (75, 15)

# Logits and loss
logits = -dists
loss = F.cross_entropy(logits, labels)
```

### Step 3: Backward Pass

```python
# Standard backpropagation
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

### Step 4: Metrics

```python
# Accuracy
preds = logits.argmax(dim=1)
acc = (preds == labels).float().mean()

# Log to MLflow
mlflow.log_metric('train_loss', loss.item())
mlflow.log_metric('train_acc', acc.item())
```

## Input Size Handling

EfficientNet-B1 requires minimum input size to avoid kernel size errors. V4 handles this automatically:

```python
# Minimum size: 32×32
min_h, min_w = 32, 32

if h < min_h or w < min_w:
    # If padding would exceed input size, use interpolation
    if pad_h >= h or pad_w >= w:
        x = F.interpolate(x, size=(max(h, min_h), max(w, min_w)), mode='bilinear')
    else:
        # Otherwise use constant padding
        x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)
```

**Why this is needed**:
- EfficientNet uses multiple stride-2 downsampling layers
- Very small inputs (< 32×32) become too small after downsampling
- Padding or interpolation ensures minimum size is met

## Comparison with V1

| Aspect | V1 (ResNet) | V4 (EfficientNet-B1) |
|--------|-------------|----------------------|
| **Encoder** | Custom ResNet (3-4 blocks) | EfficientNet-B1 (pretrained) |
| **Parameters** | ~0.5M | ~8M (pretrained) |
| **Pretraining** | None (from scratch) | ImageNet pretrained |
| **Attention** | None | Built-in SE blocks |
| **Memory** | ~2GB | ~3GB |
| **Training Time** | ~2-3 hours | ~2-3 hours |
| **FLOPs** | ~240M | ~700M |
| **Embedding Dim** | 2048 | 2048 |
| **Distance** | Euclidean | Euclidean |
| **Features** | PCEN | PCEN |
| **k-way** | 15 | 15 |
| **Negative Segments** | CSV | CSV |
| **Monitor** | F-measure | F-measure |
| **Expected F-measure** | 48.925% | Target: >48.925% |

**Key Differences**:
1. **Encoder**: EfficientNet-B1 replaces custom ResNet
2. **Pretraining**: ImageNet weights provide better initialization
3. **Attention**: Built-in SE blocks (no additional attention modules)
4. **Parameters**: More parameters but better parameter efficiency
5. **Everything else**: Identical to best V1 configuration

## Strengths and Weaknesses

### Strengths

✅ **Better Feature Extraction**
- EfficientNet's compound scaling provides richer embeddings
- ImageNet pretraining helps with initialization
- Built-in SE attention focuses on important channels

✅ **Parameter Efficiency**
- Compound scaling balances depth, width, and resolution
- More efficient than standard ResNet blocks (MBConv)
- Better accuracy per parameter

✅ **Memory Efficient**
- Fits comfortably on 8GB GPU (~3GB usage)
- Leaves room for larger batches if needed

✅ **Fast Training**
- ~2-3 hours for 200 epochs
- Fits within 3-4 hour constraint
- ImageNet pretraining helps convergence

✅ **Proven Architecture**
- EfficientNet is state-of-the-art for image classification
- Well-tested and optimized
- Good transfer learning capabilities

### Weaknesses

❌ **More Parameters**
- ~8M parameters vs ~0.5M for V1
- More memory and compute required
- Slower inference than V1

❌ **Domain Mismatch**
- Pretrained on ImageNet (natural images)
- Spectrograms are different domain
- May require more fine-tuning

❌ **Input Adaptation Required**
- Must replicate single channel to 3 channels
- Must handle small inputs (padding/interpolation)
- Adds slight overhead

❌ **No Additional Attention**
- Only built-in SE blocks
- No temporal attention like V2
- May miss some temporal patterns

## Usage Examples

### Basic Training

```bash
# Train V4 with default settings
g5 train v4 --exp-name v4_baseline
```

### Custom Learning Rate

```bash
# Train with custom learning rate
g5 train v4 --exp-name v4_custom_lr \
    arch.training.learning_rate=0.0005
```

### Change EfficientNet Variant

```bash
# Use EfficientNet-B0 (smaller, faster)
g5 train v4 --exp-name v4_b0 \
    arch.model.encoder_model_name=efficientnet-b0

# Use EfficientNet-B2 (larger, more accurate)
g5 train v4 --exp-name v4_b2 \
    arch.model.encoder_model_name=efficientnet-b2
```

### Disable Pretraining

```bash
# Train from scratch (no ImageNet weights)
g5 train v4 --exp-name v4_no_pretrain \
    arch.model.pretrained=false
```

### Adjust Dropout

```bash
# Train with different dropout
g5 train v4 --exp-name v4_dropout \
    arch.model.dropout=0.2
```

### Use Cosine Distance

```bash
# Train with cosine distance instead of Euclidean
g5 train v4 --exp-name v4_cosine \
    arch.model.distance=cosine
```

### Testing a Checkpoint

```bash
# Test V4 checkpoint from weights folder
g5 test v4 \
    arch.training.load_weight_from=/data/msc-proj/weights/v4-pcen-neg-csv-kway-15-f/checkpoints/best.ckpt
```

## Output Location

**Important**: All V4 training outputs are stored in `/data/msc-proj/weights/` directory:

```
/data/msc-proj/weights/
└── v4-pcen-neg-csv-kway-15-f/
    ├── checkpoints/
    │   ├── best.ckpt          # Best checkpoint (F-measure)
    │   ├── last.ckpt          # Last checkpoint
    │   └── epoch_*.ckpt       # Epoch checkpoints
    ├── val_eval/              # Validation evaluations
    └── mlflow_experiments/    # MLflow tracking data
```

**MLflow UI**: To view training metrics, run:

```bash
mlflow ui --backend-store-uri /data/msc-proj/weights/v4-pcen-neg-csv-kway-15-f/mlflow_experiments
```

Then open `http://localhost:5000` in your browser.

## Implementation Files

**Main Architecture**:
- [archs/v4/arch.py:28-128](../archs/v4/arch.py#L28-L128) - EfficientNetEncoder
- [archs/v4/arch.py:131-245](../archs/v4/arch.py#L131-L245) - ProtoNetV4

**Training Logic**:
- [archs/v4/lightning_module.py](../archs/v4/lightning_module.py) - PyTorch Lightning module

**Configuration**:
- [conf/arch/v4.yaml](../conf/arch/v4.yaml) - Default hyperparameters

**Documentation**:
- [archs/v4/ARCHITECTURE.md](../archs/v4/ARCHITECTURE.md) - Local architecture documentation

## Related Pages

- **[Architecture Overview](Architecture-Overview)** - Compare all architectures
- **[V1 Architecture](V1-Architecture)** - Baseline ResNet architecture
- **[V2 Architecture](V2-Architecture)** - ResNet + Attention architecture
- **[V3 Architecture](V3-Architecture)** - Transformer architecture
- **[Training Guide](Training-Guide)** - How to train V4
- **[Prototypical Networks](Prototypical-Networks)** - Algorithm explanation
- **[Configuration](Configuration)** - Config parameters

## Research Foundations

V4 incorporates ideas from:

1. **EfficientNet** (Tan & Le, 2019) - "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"
   - Compound scaling methodology
   - Mobile inverted bottleneck blocks
   - Squeeze-and-Excitation attention

2. **Prototypical Networks** (Snell et al., 2017) - "Prototypical Networks for Few-shot Learning"
   - Few-shot learning framework
   - Prototype computation
   - Euclidean distance metric

3. **Transfer Learning** - Leveraging ImageNet pretrained weights for better initialization

## Troubleshooting

### If training is slow:
- Reduce batch size: Adjust `train_param.num_episodes`
- Use EfficientNet-B0: `arch.model.encoder_model_name=efficientnet-b0`
- Freeze backbone: Only train projection head (requires code modification)

### If out of memory:
- Use EfficientNet-B0: Smaller model variant
- Reduce batch size: Fewer episodes per epoch
- Enable gradient checkpointing: Trade compute for memory (requires code modification)

### If performance is poor:
- Ensure pretrained weights are loaded: `arch.model.pretrained=true`
- Try different EfficientNet variant: B0, B1, B2
- Adjust learning rate: `arch.training.learning_rate=0.0005`
- Train longer: Increase `arch.training.max_epochs`

### If kernel size errors occur:
- Check input size: Should be at least 32×32 after padding
- Verify padding logic: See `EfficientNetEncoder.forward()`
- Report issue: This should be handled automatically

---

*V4 leverages EfficientNet's compound scaling and ImageNet pretraining to improve feature extraction while maintaining V1's proven training configuration, making it a promising alternative for few-shot bioacoustic event detection.*

