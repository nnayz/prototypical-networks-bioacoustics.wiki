# V1 Architecture

V1 is the baseline ResNet-style prototypical network architecture, providing a simple and reliable foundation for few-shot bioacoustic event detection.

## Overview

**Purpose**: Fast, stable baseline matching the DCASE approach

**Key Characteristics**:
- ResNet-style encoder with BasicBlocks
- Fixed Euclidean distance metric
- 2048-dimensional embeddings
- No attention mechanisms
- No data augmentation

## Architecture Diagram

```
┌──────────────────────────────────────────────────────────────┐
│                    V1 PROTONET ARCHITECTURE                  │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  Input: (B, 128, T)                                         │
│    Log-mel spectrogram                                      │
│    ↓                                                         │
│  Reshape: (B, 1, 128, T)                                    │
│    Add channel dimension                                    │
│    ↓                                                         │
│  ┌────────────────────────────────────────┐                 │
│  │         RESNET ENCODER                 │                 │
│  ├────────────────────────────────────────┤                 │
│  │                                        │                 │
│  │  Layer 1: BasicBlock                   │                 │
│  │    Conv3x3(1 → 64)                     │                 │
│  │    BatchNorm + LeakyReLU               │                 │
│  │    Conv3x3(64 → 64) × 3                │                 │
│  │    Residual + MaxPool(stride=2)        │                 │
│  │    Output: (B, 64, 64, T/2)            │                 │
│  │    ↓                                    │                 │
│  │  Layer 2: BasicBlock                   │                 │
│  │    Conv3x3(64 → 128)                   │                 │
│  │    Conv3x3(128 → 128) × 3              │                 │
│  │    Residual + MaxPool(stride=2)        │                 │
│  │    Output: (B, 128, 32, T/4)           │                 │
│  │    ↓                                    │                 │
│  │  Layer 3: BasicBlock                   │                 │
│  │    Conv3x3(128 → 64)                   │                 │
│  │    Conv3x3(64 → 64) × 3                │                 │
│  │    Residual + MaxPool(stride=2)        │                 │
│  │    DropBlock (p=0.1)                   │                 │
│  │    Output: (B, 64, 16, T/8)            │                 │
│  │    ↓                                    │                 │
│  │  AdaptiveAvgPool → (B, 64, 4, 8)       │                 │
│  │    ↓                                    │                 │
│  │  Flatten → (B, 2048)                   │                 │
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

### BasicBlock

The core building block of the encoder:

```python
class BasicBlock(nn.Module):
    """
    3-layer residual block with batch normalization.

    Structure:
        Conv3x3 → BN → ReLU →
        Conv3x3 → BN → ReLU →
        Conv3x3 → BN → (+residual) → ReLU → MaxPool → Dropout
    """

    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 drop_rate=0.0, non_linearity='leaky_relu'):
        super().__init__()

        # Three convolutional layers
        self.conv1 = conv3x3(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = conv3x3(planes, planes)
        self.bn3 = nn.BatchNorm2d(planes)

        # Activation
        self.relu = nn.LeakyReLU(0.1) if non_linearity == 'leaky_relu' else nn.ReLU()

        # Downsampling and pooling
        self.maxpool = nn.MaxPool2d(stride)
        self.downsample = downsample
        self.drop_rate = drop_rate

    def forward(self, x):
        residual = x

        # Main path
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        # Skip connection
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual

        # Final activation and pooling
        out = self.relu(out)
        out = self.maxpool(out)
        out = F.dropout(out, p=self.drop_rate, training=self.training)

        return out
```

**Key Features**:
- **3 Convolutional Layers**: More depth than standard 2-layer ResNet blocks
- **Batch Normalization**: Stabilizes training
- **LeakyReLU**: Prevents dying ReLU problem (slope=0.1)
- **Residual Connection**: Improves gradient flow
- **MaxPooling**: Reduces spatial dimensions
- **Dropout**: Regularization (10% drop rate)

### ResNetEncoder

Stacks BasicBlocks to create the full encoder:

```python
class ResNetEncoder(nn.Module):
    """
    ResNet-style encoder for audio spectrograms.

    Architecture:
        Input (1, 128, T) →
        Layer1 (1 → 64) →
        Layer2 (64 → 128) →
        Layer3 (128 → 64) →
        AdaptiveAvgPool →
        Flatten → 2048-dim embedding
    """

    def __init__(self, embedding_dim=2048, drop_rate=0.1,
                 non_linearity='leaky_relu', time_max_pool_dim=4, layer_4=False):
        super().__init__()

        self.inplanes = 1

        # Three main layers (layer4 optional)
        self.layer1 = self._make_layer(BasicBlock, 64, stride=2)
        self.layer2 = self._make_layer(BasicBlock, 128, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 64, stride=2,
                                       drop_block=True, block_size=5)
        if layer_4:
            self.layer4 = self._make_layer(BasicBlock, 64, stride=2,
                                          drop_block=True, block_size=5)

        # Adaptive pooling to fixed size
        self.pool_avg = nn.AdaptiveAvgPool2d((
            time_max_pool_dim,
            int(embedding_dim / (time_max_pool_dim * 64))
        ))

    def forward(self, x):
        # x: (B, T, F) → (B, 1, T, F)
        num_samples, seq_len, mel_bins = x.shape
        x = x.view(-1, 1, seq_len, mel_bins)

        # Pass through layers
        x = self.layer1(x)  # (B, 64, T/2, F/2)
        x = self.layer2(x)  # (B, 128, T/4, F/4)
        x = self.layer3(x)  # (B, 64, T/8, F/8)
        if hasattr(self, 'layer4'):
            x = self.layer4(x)

        # Adaptive pooling and flatten
        x = self.pool_avg(x)  # (B, 64, 4, 8)
        return x.view(x.size(0), -1)  # (B, 2048)
```

**Layer Configuration**:

| Layer | Input Channels | Output Channels | Stride | Output Size |
|-------|---------------|----------------|--------|-------------|
| Layer1 | 1 | 64 | 2 | (64, 64, T/2) |
| Layer2 | 64 | 128 | 2 | (128, 32, T/4) |
| Layer3 | 128 | 64 | 2 | (64, 16, T/8) |
| AdaptiveAvgPool | 64 | 64 | - | (64, 4, 8) |
| Flatten | - | - | - | 2048 |

**Design Choices**:
- **Channel Reduction**: 1 → 64 → 128 → 64 (bottleneck design)
- **Spatial Reduction**: 3× MaxPool with stride=2
- **Adaptive Pooling**: Handles variable-length inputs
- **Fixed Output**: Always produces 2048-dim embeddings

### ProtoNet

The complete prototypical network:

```python
class ProtoNet(nn.Module):
    """
    Prototypical Network for few-shot classification.

    Forward pass:
        1. Encode support and query sets
        2. Compute class prototypes (mean of support embeddings)
        3. Compute distances from queries to prototypes
        4. Convert distances to logits (-distance)
        5. Cross-entropy loss
    """

    def __init__(self, emb_dim=2048, distance='euclidean',
                 drop_rate=0.1, non_linearity='leaky_relu'):
        super().__init__()

        self.encoder = ResNetEncoder(
            embedding_dim=emb_dim,
            drop_rate=drop_rate,
            non_linearity=non_linearity
        )
        self.distance = Distance(distance.lower())

    @staticmethod
    def euclidean_dist(x, y):
        """
        Compute squared Euclidean distance.

        Args:
            x: (Nq, D) query embeddings
            y: (Nc, D) prototype embeddings

        Returns:
            distances: (Nq, Nc)
        """
        n, m, d = x.size(0), y.size(0), x.size(1)

        x_exp = x.unsqueeze(1).expand(n, m, d)  # (Nq, Nc, D)
        y_exp = y.unsqueeze(0).expand(n, m, d)  # (Nq, Nc, D)

        return torch.pow(x_exp - y_exp, 2).sum(dim=2)  # (Nq, Nc)

    def _compute_prototypes(self, embeddings, labels):
        """
        Compute class prototypes by averaging support embeddings.

        Args:
            embeddings: (Ns, D) support embeddings
            labels: (Ns,) support labels

        Returns:
            prototypes: (Nc, D)
            class_ids: (Nc,) unique class IDs
        """
        class_ids = torch.unique(labels)
        protos = []

        for c in class_ids:
            mask = (labels == c)
            protos.append(embeddings[mask].mean(dim=0))

        prototypes = torch.stack(protos, dim=0)
        return prototypes, class_ids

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

From [conf/arch/v1.yaml](../conf/arch/v1.yaml):

```yaml
arch:
  name: v1

  model:
    encoder_type: resnet
    embedding_dim: 2048
    distance: euclidean
    dropout: 0.1
    non_linearity: leaky_relu
    use_layer_4: false

  training:
    max_epochs: 200
    learning_rate: 0.001
    weight_decay: 1e-4
    optimizer: adamw
    scheduler: step
    scheduler_step_size: 10
    scheduler_gamma: 0.65
    load_weight_from: null

  augmentation:
    enabled: false
```

### Learning Rate Schedule

**Scheduler**: StepLR with γ=0.65

```
Epoch   Learning Rate
0-9     0.001
10-19   0.00065
20-29   0.000423
30-39   0.000275
...
```

**Decay Visualization**:
```
LR
^
|  *
|   *
|    *
|     *
|      *
|       *
|        *
|         *...
+----------------> Epoch
0  10  20  30  ...
```

### Episode Configuration

```yaml
train_param:
  k_way: 10         # 10 classes per episode
  n_shot: 5         # 5 support examples per class
  n_query: 5        # 5 query examples per class
  num_episodes: 2000  # Episodes per epoch
```

**Episode Structure**:
- **Support Set**: 10 classes × 5 examples = 50 samples
- **Query Set**: 10 classes × 5 examples = 50 samples
- **Total per episode**: 100 samples

## Model Statistics

### Parameters

```python
Total Parameters: ~500k
Trainable Parameters: ~500k

Breakdown:
  Layer1 (BasicBlock): ~40k
  Layer2 (BasicBlock): ~170k
  Layer3 (BasicBlock): ~290k
  Total: ~500k
```

### Memory Requirements

**Training**:
- Model: ~2MB
- Batch (100 samples): ~50MB
- Gradients: ~2MB
- Activations: ~500MB
- **Total**: ~2GB VRAM

**Inference**:
- Model: ~2MB
- Single sample: ~1MB
- **Total**: ~10MB

### Computational Complexity

**FLOPs per forward pass** (approximate):

```
Layer1: 128 × 64 × T/2 × 3 × 3 × 3 = ~110M FLOPs
Layer2: 64 × 128 × T/4 × 3 × 3 × 3 = ~88M FLOPs
Layer3: 128 × 64 × T/8 × 3 × 3 × 3 = ~44M FLOPs

Total: ~240M FLOPs per sample (for T=86 frames)
```

## Training Process

### Step 1: Episode Sampling

```python
# Sample k_way=10 classes randomly
classes = random.sample(all_classes, k=10)

# For each class, sample n_shot=5 support + n_query=5 query
for cls in classes:
    support_samples = random.sample(class_data[cls], k=5)
    query_samples = random.sample(class_data[cls], k=5)
```

### Step 2: Forward Pass

```python
# Encode support and query
emb_support = encoder(support_x)  # (50, 2048)
emb_query = encoder(query_x)      # (50, 2048)

# Compute prototypes (mean per class)
prototypes = []
for c in range(10):
    proto_c = emb_support[c*5:(c+1)*5].mean(dim=0)  # (2048,)
    prototypes.append(proto_c)
prototypes = torch.stack(prototypes)  # (10, 2048)

# Compute distances
dists = euclidean_dist(emb_query, prototypes)  # (50, 10)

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

## Euclidean Distance Computation

### Mathematical Formula

For query embedding $\mathbf{q} \in \mathbb{R}^D$ and prototype $\mathbf{p}_c \in \mathbb{R}^D$:

$$
d(\mathbf{q}, \mathbf{p}_c) = ||\mathbf{q} - \mathbf{p}_c||^2 = \sum_{i=1}^{D} (q_i - p_{c,i})^2
$$

### Implementation

```python
def euclidean_dist(query, proto):
    """
    Vectorized squared Euclidean distance.

    Args:
        query: (Nq, D)
        proto: (Nc, D)

    Returns:
        dist: (Nq, Nc)
    """
    Nq, D = query.shape
    Nc, _ = proto.shape

    # Expand dimensions for broadcasting
    query_exp = query.unsqueeze(1)  # (Nq, 1, D)
    proto_exp = proto.unsqueeze(0)  # (1, Nc, D)

    # Compute pairwise squared differences
    diff = query_exp - proto_exp  # (Nq, Nc, D)
    dist = (diff ** 2).sum(dim=2)  # (Nq, Nc)

    return dist
```

### Example

```python
# 3 queries, 2 prototypes, 4 dimensions
query = torch.tensor([
    [1.0, 2.0, 3.0, 4.0],  # q1
    [5.0, 6.0, 7.0, 8.0],  # q2
    [9.0, 10., 11., 12.]   # q3
])

proto = torch.tensor([
    [1.0, 2.0, 3.0, 4.0],  # p1 (same as q1)
    [0.0, 0.0, 0.0, 0.0]   # p2
])

dist = euclidean_dist(query, proto)
# Result:
# [[  0.0,  30.0],   # q1 to [p1, p2]
#  [ 64.0, 174.0],   # q2 to [p1, p2]
#  [256.0, 446.0]]   # q3 to [p1, p2]
```

## Strengths and Weaknesses

### Strengths

✅ **Simple and Reliable**
- Easy to understand and debug
- Proven architecture (ResNet)
- Stable training

✅ **Fast Training**
- ~3-4 hours for 200 epochs
- Low memory usage (~2GB)
- Quick iteration cycles

✅ **Good Baseline**
- Competitive performance
- Matches DCASE baseline approach
- Solid foundation for comparisons

✅ **Flexible**
- Handles variable-length inputs
- Works with logmel or PCEN features
- Easy to modify and extend

### Weaknesses

❌ **No Attention**
- Cannot focus on important time frames or frequencies
- Treats all parts of spectrogram equally

❌ **Fixed Distance**
- Euclidean distance may not be optimal
- Cannot adapt to task-specific similarity

❌ **Limited Capacity**
- Fewer parameters than V2/V3
- May underfit on complex datasets

❌ **No Augmentation**
- Prone to overfitting without augmentation
- Less robust to variations

## Usage Examples

### Basic Training

```bash
# Train V1 with default settings
g5 train v1 --exp-name v1_baseline
```

### Custom Hyperparameters

```bash
# Train with custom learning rate and dropout
g5 train v1 --exp-name v1_custom \
    arch.training.learning_rate=0.0005 \
    arch.model.dropout=0.2
```

### Change Episode Configuration

```bash
# Train with 5-way 3-shot
g5 train v1 --exp-name v1_5way \
    train_param.k_way=5 \
    train_param.n_shot=3
```

### Use Cosine Distance

```bash
# Train with cosine distance instead of Euclidean
g5 train v1 --exp-name v1_cosine \
    arch.model.distance=cosine
```

### Enable Layer 4

```bash
# Enable optional 4th layer (more capacity)
g5 train v1 --exp-name v1_layer4 \
    arch.model.use_layer_4=true
```

## Implementation Files

**Main Architecture**:
- [archs/v1/arch.py:86-191](../archs/v1/arch.py#L86-L191) - ResNetEncoder
- [archs/v1/arch.py:193-311](../archs/v1/arch.py#L193-L311) - ProtoNet

**Training Logic**:
- [archs/v1/lightning_module.py](../archs/v1/lightning_module.py) - PyTorch Lightning module

**Configuration**:
- [conf/arch/v1.yaml](../conf/arch/v1.yaml) - Default hyperparameters

## Related Pages

- **[Architecture Overview](Architecture-Overview)** - Compare all architectures
- **[V2 Architecture](V2-Architecture)** - Enhanced version with attention
- **[V3 Architecture](V3-Architecture)** - Transformer-based version
- **[Training Guide](Training-Guide)** - How to train V1
- **[Prototypical Networks](Prototypical-Networks)** - Algorithm explanation

---

*V1 provides a simple, fast, and reliable baseline for few-shot bioacoustic event detection, making it ideal for quick experiments and initial development.*
