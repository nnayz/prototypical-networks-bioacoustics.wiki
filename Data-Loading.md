# Data Loading

This page explains how data is loaded and organized for episodic training using PyTorch Lightning DataModule and custom datasets.

## Overview

The data loading pipeline handles:
1. **Annotation parsing** - Reading CSV files
2. **Episode construction** - Sampling N-way K-shot episodes
3. **Feature loading** - Loading pre-computed .npy arrays
4. **Batching** - Creating batches with proper structure

```
┌─────────────────────────────────────────────────────────────────┐
│                    DATA LOADING PIPELINE                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  CSV Annotations                                                │
│       ↓                                                         │
│  Annotation Service (parse events)                              │
│       ↓                                                         │
│  Episode Dataset (N-way K-shot sampling)                        │
│       ↓                                                         │
│  Identity Batch Sampler (preserve structure)                    │
│       ↓                                                         │
│  DataLoader (PyTorch)                                           │
│       ↓                                                         │
│  Batch: {support_x, support_y, query_x, query_y}               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## DataModule Architecture

### PyTorch Lightning DataModule

**File**: `preprocessing/datamodule.py`

**Class**: `DCASEFewShotDataModule`

**Purpose**: Manages all data loading for training, validation, and testing.

```python
class DCASEFewShotDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for few-shot bioacoustic detection.

    Handles:
    - Training: Episodic sampling (N-way K-shot)
    - Validation: Episode-based evaluation
    - Testing: Sliding window inference
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage: str = None):
        """Initialize datasets based on stage (fit/validate/test)"""
        if stage == 'fit' or stage is None:
            self.train_dataset = self._create_train_dataset()
            self.val_dataset = self._create_val_dataset()

        if stage == 'test':
            self.test_dataset = self._create_test_dataset()

    def train_dataloader(self) -> DataLoader:
        """Return training DataLoader with episodic sampling"""
        return DataLoader(
            self.train_dataset,
            batch_sampler=IdentityBatchSampler(...),
            num_workers=self.cfg.runtime.num_workers,
        )

    def val_dataloader(self) -> DataLoader:
        """Return validation DataLoader"""
        return DataLoader(
            self.val_dataset,
            batch_sampler=IdentityBatchSampler(...),
            num_workers=self.cfg.runtime.num_workers,
        )

    def test_dataloader(self) -> DataLoader:
        """Return test DataLoader with sliding windows"""
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.cfg.runtime.num_workers,
        )
```

## Training Dataset

### PrototypeDynamicArrayDataSet

**File**: `preprocessing/sequence_data/dynamic_pcen_dataset.py`

**Purpose**: Samples N-way K-shot episodes for training.

**Key Features**:
- Dynamic segment sampling from pre-computed features
- Episodic training (N classes, K support + Q query per class)
- Class-balanced sampling
- Optional negative contrast sampling

**Initialization**:
```python
dataset = PrototypeDynamicArrayDataSet(
    audio_dirs=['/data/Training_Set/BV', ...],
    k_way=10,           # 10 classes per episode
    n_shot=5,           # 5 support examples per class
    n_query=5,          # 5 query examples per class
    seg_len=0.2,        # 200ms segments
    feature_type='logmel',
    sr=22050,
    hop_mel=256,
    num_episodes=2000,  # Episodes per epoch
)
```

**Episode Sampling Process**:
```python
def __getitem__(self, index: int):
    """
    Sample one episode.

    Returns:
        support_x: (N*K, n_mels, frames) - Support features
        support_y: (N*K,) - Support labels
        query_x: (N*Q, n_mels, frames) - Query features
        query_y: (N*Q,) - Query labels
    """
    # 1. Sample k_way random classes
    episode_classes = random.sample(self.all_classes, self.k_way)

    support_x, support_y = [], []
    query_x, query_y = [], []

    for class_idx, class_name in enumerate(episode_classes):
        # 2. Get all positive events for this class
        events = self.class_to_events[class_name]

        # 3. Sample n_shot + n_query events
        selected_events = random.sample(events, self.n_shot + self.n_query)

        # 4. Split into support and query
        support_events = selected_events[:self.n_shot]
        query_events = selected_events[self.n_shot:]

        # 5. Load features for each event
        for event in support_events:
            features = self._load_segment_features(event)
            support_x.append(features)
            support_y.append(class_idx)

        for event in query_events:
            features = self._load_segment_features(event)
            query_x.append(features)
            query_y.append(class_idx)

    # 6. Convert to tensors
    support_x = torch.stack(support_x)  # (N*K, n_mels, frames)
    support_y = torch.tensor(support_y)  # (N*K,)
    query_x = torch.stack(query_x)       # (N*Q, n_mels, frames)
    query_y = torch.tensor(query_y)      # (N*Q,)

    return support_x, support_y, query_x, query_y
```

**Feature Loading**:
```python
def _load_segment_features(self, event: dict) -> torch.Tensor:
    """
    Load features for a specific event.

    Args:
        event: {
            'audio_path': '/path/to/audio.wav',
            'start_time': 10.5,
            'end_time': 10.7,
        }

    Returns:
        features: (n_mels, frames) tensor
    """
    # Load pre-computed feature array
    npy_path = event['audio_path'].replace('.wav', f'_{self.feature_type}.npy')
    full_features = np.load(npy_path)  # (128, T)

    # Convert time to frame indices
    start_frame = int(event['start_time'] * self.sr / self.hop_mel)
    end_frame = int(event['end_time'] * self.sr / self.hop_mel)

    # Extract segment
    segment = full_features[:, start_frame:end_frame]

    # Pad or truncate to fixed length
    target_frames = int(self.seg_len * self.sr / self.hop_mel)
    segment = self._resize_segment(segment, target_frames)

    return torch.from_numpy(segment).float()
```

## Validation Dataset

### PrototypeDynamicArrayDataSetVal

**File**: `preprocessing/sequence_data/dynamic_pcen_dataset_val.py`

**Purpose**: Similar to training dataset but for validation episodes.

**Differences from Training**:
- Uses validation set classes (no overlap with training)
- Fewer episodes per epoch (200 vs 2000)
- Same episodic structure for consistent evaluation

## Test Dataset

### PrototypeTestSet

**File**: `preprocessing/sequence_data/test_loader_ada_seglen_better_neg_v2.py`

**Purpose**: Sliding window inference on test audio files.

**Key Features**:
- First 5 POS examples as support set
- Sliding window over entire audio
- Negative prototype from unlabeled regions
- Adaptive segment length

**Structure**:
```python
def __getitem__(self, index: int):
    """
    Get one test file with support set and sliding windows.

    Returns:
        {
            'audio_name': str,
            'support_pos': (5, n_mels, frames),  # 5 positive examples
            'support_neg': (N, n_mels, frames),  # N negative examples
            'query_segments': (M, n_mels, frames),  # M sliding windows
            'query_times': (M, 2),  # Start/end times for each window
        }
    """
    audio_file = self.audio_files[index]

    # 1. Get first 5 POS examples as support
    support_pos = self._load_first_5_pos(audio_file)

    # 2. Sample negative examples from unlabeled regions
    support_neg = self._sample_negatives(audio_file, n_samples=150)

    # 3. Create sliding windows over entire audio
    query_segments, query_times = self._create_sliding_windows(
        audio_file,
        seg_len=0.2,
        hop_seg=0.05
    )

    return {
        'audio_name': audio_file.name,
        'support_pos': support_pos,
        'support_neg': support_neg,
        'query_segments': query_segments,
        'query_times': query_times,
    }
```

## Identity Batch Sampler

### IdentityBatchSampler

**File**: `preprocessing/sequence_data/identity_sampler.py`

**Purpose**: Preserve episode structure during batching.

**Why Needed**: Standard PyTorch samplers shuffle data, which breaks episode structure. We need to keep support and query sets together.

```python
class IdentityBatchSampler:
    """
    Returns batches as-is without shuffling.

    For episodic training, each dataset item is already a complete episode,
    so we just return sequential indices.
    """

    def __init__(self, batch_size: int, num_batches: int):
        self.batch_size = batch_size
        self.num_batches = num_batches

    def __iter__(self):
        for i in range(self.num_batches):
            # Each episode is one batch
            yield list(range(i * self.batch_size, (i + 1) * self.batch_size))

    def __len__(self):
        return self.num_batches
```

**Usage**:
```python
# For training
batch_size = k_way * (n_shot + n_query)  # 10 * (5 + 5) = 100
sampler = IdentityBatchSampler(batch_size=100, num_batches=2000)

dataloader = DataLoader(
    dataset,
    batch_sampler=sampler,  # Use custom sampler
    num_workers=4,
)
```

## Data Flow Diagram

### Training

```
Episode 0:
  Dataset[0] → Sample 10 classes
            → Sample 5+5 examples per class
            → Load 100 segments from .npy files
            → Return (support_x, support_y, query_x, query_y)

Batch Sampler → Return episode 0 as batch
             → Shape: ([50, 128, 17], [50], [50, 128, 17], [50])

DataLoader → Collate batch
          → Pass to model

Model Forward:
  support_x → Encoder → Embeddings (50, 2048)
  Embeddings → Group by class → Prototypes (10, 2048)
  query_x → Encoder → Embeddings (50, 2048)
  Distance(query_embeddings, prototypes) → Predictions
```

### Testing

```
Test File 0:
  Load audio annotations
  → Extract first 5 POS examples
  → Sample 150 NEG examples
  → Create sliding windows (hop=0.05s)
  → Return support + query windows

Model Forward:
  Support POS → Encoder → Mean → Prototype_pos
  Support NEG → Encoder → Mean → Prototype_neg
  For each query window:
    Query → Encoder → Embedding
    Distance(embedding, [proto_pos, proto_neg])
    → Classification score
```

## Configuration

From `conf/config.yaml`:

```yaml
train_param:
  seg_len: 0.2          # Segment length (seconds)
  hop_seg: 0.05         # Sliding window hop
  k_way: 10             # Classes per episode
  n_shot: 5             # Support examples per class
  n_query: 5            # Query examples per class
  num_episodes: 2000    # Episodes per epoch

eval_param:
  seg_len: 0.2          # Same as training
  hop_seg: 0.05         # For sliding window
  samples_neg: 150      # Negative examples for testing
  num_episodes: 200     # Validation episodes

runtime:
  num_workers: 4        # DataLoader workers
```

## Memory Considerations

### Per Episode (Training)

```
Batch size: k_way * (n_shot + n_query) = 10 * (5 + 5) = 100 segments

Segment shape: (128, 17)  # 128 mel bins, 17 frames (0.2s)

Memory per batch:
  Features: 100 * 128 * 17 * 4 bytes (float32) ≈ 0.87 MB
  Labels: 100 * 4 bytes ≈ 0.4 KB

Total: < 1 MB per batch
```

Very efficient! Can use large batch sizes.

### DataLoader Workers

```yaml
runtime:
  num_workers: 4  # Recommended: 2-8
```

**Trade-offs**:
- More workers → Faster data loading
- More workers → More RAM usage
- Too many workers → Overhead

**Recommendation**: Start with 4, adjust based on CPU/GPU balance.

## Best Practices

### 1. Pre-compute Features

Always export features before training:
```bash
g5 export-features --split all
```

Loading .npy is much faster than computing STFT on-the-fly.

### 2. Check Data Before Training

```bash
# Verify features exist
g5 check-features

# Check annotations are parsed correctly
python -c "
from preprocessing.ann_service import parse_positive_events_train
events = parse_positive_events_train('Training_Set/BV/BV_file1.csv', 'CLASS_1')
print(f'Found {len(events)} events')
"
```

### 3. Monitor DataLoader Speed

If training is slow:
```python
# Add timing to training loop
import time
for batch in dataloader:
    start = time.time()
    # ... training step ...
    print(f'Batch time: {time.time() - start:.3f}s')
```

If data loading is slow:
- Increase `num_workers`
- Check disk I/O (use SSD if possible)
- Reduce feature resolution

### 4. Handle Class Imbalance

Dataset automatically handles imbalance by:
- Sampling classes uniformly (not weighted by class size)
- Sampling with replacement if class has < K+Q examples

## Troubleshooting

### Issue: DataLoader is slow

**Solutions**:
```yaml
# Increase workers
runtime.num_workers: 8

# Use faster storage (SSD vs HDD)

# Reduce feature resolution
features.n_mels: 64
```

### Issue: Out of memory

**Solutions**:
```yaml
# Reduce episodes
train_param.num_episodes: 1000

# Reduce k_way (smaller batches)
train_param.k_way: 5

# Reduce workers
runtime.num_workers: 2
```

### Issue: "No events found for class X"

**Causes**:
- Annotation file format incorrect
- Class name mismatch

**Solution**:
```bash
# Check CSV format
head Training_Set/BV/BV_file1.csv

# Verify class names match
python -c "
import pandas as pd
df = pd.read_csv('Training_Set/BV/BV_file1.csv')
print(df.columns)
"
```

## Related Pages

- **[Feature Extraction](Feature-Extraction)** - How .npy files are created
- **[Annotation Format](Annotation-Format)** - CSV format specification
- **[Episodic Training](Episodic-Training)** - N-way K-shot paradigm
- **[Configuration](Configuration)** - Data loading parameters
- **[Project Structure](Project-Structure)** - Code organization

## Code References

- **DataModule**: [`preprocessing/datamodule.py`](../preprocessing/datamodule.py)
- **Training Dataset**: [`preprocessing/sequence_data/dynamic_pcen_dataset.py`](../preprocessing/sequence_data/dynamic_pcen_dataset.py)
- **Test Dataset**: [`preprocessing/sequence_data/test_loader_ada_seglen_better_neg_v2.py`](../preprocessing/sequence_data/test_loader_ada_seglen_better_neg_v2.py)
- **Identity Sampler**: [`preprocessing/sequence_data/identity_sampler.py`](../preprocessing/sequence_data/identity_sampler.py)

---

*The data loading pipeline efficiently manages episodic sampling for few-shot learning while leveraging pre-computed features for fast training.*
