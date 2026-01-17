# Project Structure

This page explains the organization of the codebase and the purpose of each module.

## Directory Layout

```
uhh_project_dsai/
├── main.py                    # CLI entry point
├── pyproject.toml             # Project configuration & dependencies
├── README.md                  # Project overview
│
├── conf/                      # Hydra configuration
│   ├── config.yaml            # Main configuration
│   ├── arch/                  # Architecture configs
│   ├── callbacks/             # Training callbacks
│   ├── logger/                # Logging configuration
│   └── trainer/               # Lightning trainer config
│
├── archs/                     # Model architectures
│   ├── train.py               # Architecture-agnostic training script
│   ├── v1/                    # V1: ResNet baseline
│   ├── v2/                    # V2: ResNet + Attention
│   └── v3/                    # V3: Audio Spectrogram Transformer
│
├── preprocessing/             # Data pipeline
│   ├── preprocess.py          # Audio → features
│   ├── feature_export.py      # Feature extraction CLI
│   ├── datamodule.py          # PyTorch Lightning DataModule
│   ├── ann_service.py         # Annotation parsing
│   └── sequence_data/         # Dataset implementations
│       ├── dynamic_pcen_dataset.py
│       ├── dynamic_pcen_dataset_val.py
│       ├── test_loader_ada_seglen_better_neg_v2.py
│       └── identity_sampler.py
│
├── utils/                     # Utilities
│   ├── loss.py                # Prototypical loss functions
│   ├── metrics.py             # Evaluation metrics
│   ├── evaluation.py          # DCASE evaluation
│   ├── post_proc.py           # Post-processing
│   └── mlflow_logger.py       # MLflow integration
│
├── viz/                       # Visualization
│   └── segment_visualizer.py # Audio segment visualization
│
├── outputs/                   # Training outputs (gitignored)
│   ├── mlflow_experiments/    # MLflow tracking
│   └── logs/                  # Training logs
│
└── notebooks/                 # Jupyter notebooks (gitignored in wiki)
```

## Core Modules

### 1. Entry Point (`main.py`)

**Purpose**: Unified CLI interface using Click

**Commands**:
- `train` - Train models
- `test` - Test checkpoints
- `export-features` - Extract features
- `check-features` - Validate features
- `evaluate` - Run DCASE evaluation
- `list-data-dir` - List data directories
- `viz-segments` - Visualize segments

**Usage**:
```python
# Installed as `g5` command via pyproject.toml
[project.scripts]
g5 = "main:cli"
```

→ **[CLI Reference](CLI-Reference)** for complete command documentation

### 2. Configuration (`conf/`)

**Purpose**: Hydra-based configuration management

**Structure**:
```
conf/
├── config.yaml              # Main config
│   ├── path                 # Data paths
│   ├── features             # Audio processing
│   ├── train_param          # Training episodes
│   ├── eval_param           # Evaluation
│   └── runtime              # Device, workers
│
├── arch/                    # Architecture configs
│   ├── v1.yaml              # ResNet baseline
│   ├── v2.yaml              # ResNet + Attention
│   └── v3.yaml              # Transformer
│
├── callbacks/default.yaml   # Model checkpoint, early stopping
├── logger/mlflow.yaml       # MLflow tracking
└── trainer/default.yaml     # Lightning trainer
```

→ **[Configuration](Configuration)** for detailed parameter reference

### 3. Architectures (`archs/`)

**Purpose**: Neural network implementations

#### Training Script (`train.py`)

**Role**: Architecture-agnostic training entry point

**Key Features**:
- Dynamic module loading based on architecture choice
- Hydra configuration integration
- Deterministic training (seeded)
- Checkpoint loading
- Train/test mode switching

**Flow**:
```python
def train(cfg):
    # 1. Load architecture-specific module
    arch_module = import_module(f"archs.{cfg.arch.name}")

    # 2. Create DataModule
    datamodule = DCASEFewShotDataModule(cfg)

    # 3. Create LightningModule
    model = arch_module.get_lightning_module(cfg)

    # 4. Create Trainer
    trainer = pl.Trainer(...)

    # 5. Train or test
    if cfg.train:
        trainer.fit(model, datamodule)
    if cfg.test:
        trainer.test(model, datamodule)
```

#### V1: ResNet Baseline (`v1/`)

```
v1/
├── __init__.py              # Module exports
├── arch.py                  # Model architecture
│   ├── BasicBlock           # Residual block
│   ├── ResNetEncoder        # Encoder network
│   └── ProtoNet             # Complete model
└── lightning_module.py      # Training logic
    └── ProtoNetV1LightningModule
```

**Key Components**:
- **BasicBlock**: 3-layer residual block with batch norm
- **ResNetEncoder**: Stack of BasicBlocks + pooling
- **ProtoNet**: Encoder + distance computation
- **LightningModule**: Training loop, validation, testing

→ **[V1 Architecture](V1-Architecture)** for details

#### V2: ResNet + Attention (`v2/`)

```
v2/
├── __init__.py
├── arch.py                  # Enhanced architecture
│   ├── ResNetBlock          # Residual block with stride
│   ├── ChannelAttention     # SE-style attention
│   ├── TemporalAttention    # Multi-head attention
│   ├── ResNetAttentionEncoder
│   ├── LearnableDistanceMetric  # MLP-based distance
│   └── ProtoNetV2
├── augmentation.py          # Data augmentation
│   ├── SpecAugment
│   ├── RandomGaussianNoise
│   └── BioacousticAugmentation
└── lightning_module.py
    └── ProtoNetV2LightningModule
```

**Key Components**:
- **ChannelAttention**: Squeeze-and-Excitation module
- **TemporalAttention**: Attention over time dimension
- **LearnableDistanceMetric**: MLP learns similarity
- **BioacousticAugmentation**: SpecAugment + noise

→ **[V2 Architecture](V2-Architecture)** for details

#### V3: Audio Spectrogram Transformer (`v3/`)

```
v3/
├── __init__.py
├── arch.py                  # Transformer architecture
│   ├── PatchEmbed           # 2D patch embedding
│   ├── TransformerEncoder   # Multi-head attention
│   ├── ASTEncoder           # Full transformer
│   └── ProtoNetAST
└── lightning_module.py
    └── ProtoNetV3LightningModule
```

**Key Components**:
- **PatchEmbed**: Converts spectrogram to patches
- **TransformerEncoder**: Standard transformer layers
- **Positional Embeddings**: Learnable position encoding
- **CLS Token**: Classification token pooling

→ **[V3 Architecture](V3-Architecture)** for details

### 4. Preprocessing (`preprocessing/`)

**Purpose**: Data loading and feature extraction

#### Feature Extraction (`preprocess.py`)

**Functions**:
```python
load_audio(path, sr=22050)
    # Load audio file, resample, normalize

waveform_to_logmel(waveform, sr, n_fft, n_mels, hop_length)
    # STFT → Mel filterbank → Log scale

waveform_to_pcen(waveform, sr, n_fft, n_mels, hop_length)
    # STFT → Mel filterbank → PCEN normalization

extract_logmel_segment(audio_path, start_time, end_time, ...)
    # Extract features for specific time range
```

→ **[Feature Extraction](Feature-Extraction)** for details

#### Feature Export (`feature_export.py`)

**Purpose**: Pre-compute and save feature arrays

**Process**:
1. Collect all `.wav` files
2. For each file:
   - Load audio
   - Extract features (logmel and/or PCEN)
   - Save as `.npy` next to `.wav`
3. Verify all features exist

**Output**: `audio_logmel.npy`, `audio_pcen.npy`

#### DataModule (`datamodule.py`)

**Purpose**: PyTorch Lightning DataModule

**Class**: `DCASEFewShotDataModule`

**Methods**:
```python
setup(stage)
    # Initialize datasets for train/val/test

train_dataloader()
    # Episode-based training loader

val_dataloader()
    # Validation loader

test_dataloader()
    # Test loader with sliding windows
```

**Datasets Used**:
- Training: `PrototypeDynamicArrayDataSet`
- Validation: `PrototypeDynamicArrayDataSetVal`
- Testing: `PrototypeTestSet` or `PrototypeAdaSeglenBetterNegTestSetV2`

→ **[Data Loading](Data-Loading)** for details

#### Annotation Service (`ann_service.py`)

**Purpose**: Parse CSV annotation files

**Functions**:
```python
parse_positive_events_train(csv_path, class_name)
    # Extract POS events for a class from training CSV

parse_negative_events_train(csv_path, class_name)
    # Extract NEG events for a class

parse_positive_events_val(csv_path, first_n=None)
    # Extract POS events from validation CSV (HB format)

parse_negative_events_val(csv_path)
    # Extract negative regions from validation
```

→ **[Annotation Format](Annotation-Format)** for CSV format details

#### Sequence Datasets (`sequence_data/`)

**Datasets**:

| File | Purpose |
|------|---------|
| `dynamic_pcen_dataset.py` | Training dataset with dynamic segment sampling |
| `dynamic_pcen_dataset_val.py` | Validation dataset |
| `dynamic_pcen_dataset_first_5.py` | Training with first 5 val samples as support |
| `test_loader_ada_seglen_better_neg_v2.py` | Adaptive segment length test loader |
| `identity_sampler.py` | Batch sampler for episodic training |

**Key Classes**:
- **PrototypeDynamicArrayDataSet**: Samples N-way K-shot episodes
- **IdentityBatchSampler**: Preserves episode structure

### 5. Utilities (`utils/`)

**Purpose**: Loss functions, metrics, evaluation

#### Loss Functions (`loss.py`)

```python
prototypical_loss(embeddings, labels, n_support)
    # Standard prototypical loss

prototypical_loss_filter_negative(embeddings, labels, n_support, ...)
    # Loss with negative sample filtering

euclidean_dist(x, y)
    # Compute pairwise squared Euclidean distances
```

#### Metrics (`metrics.py`)

```python
fast_intersect(ref_intervals, est_intervals)
    # Fast interval intersection (O(N log N + M log M))

iou(interval1, interval2)
    # Intersection over union

compute_f1_score(predictions, ground_truth, threshold)
    # F1-score computation
```

→ **[Evaluation Metrics](Evaluation-Metrics)** for details

#### Evaluation (`evaluation.py`)

**Purpose**: DCASE baseline evaluation with post-processing

**Features**:
- F1-Score, Precision, Recall
- PSDS (Polyphonic Sound Detection Score)
- Threshold optimization
- Post-processing (median filtering, event merging)

#### Post-Processing (`post_proc.py`)

```python
adaptive_threshold_optimization(predictions, ground_truth)
    # Find optimal detection threshold

merge_consecutive_events(events, collar_threshold)
    # Merge nearby events

median_filter_detections(predictions, window_size)
    # Smooth predictions
```

→ **[Post-Processing](Post-Processing)** for details

### 6. Visualization (`viz/`)

**Purpose**: Audio segment visualization

**Module**: `segment_visualizer.py`

**Functions**:
```python
load_feature_array(npy_path)
    # Load pre-computed feature array

extract_segment_from_features(features, start_time, end_time, sr, hop)
    # Extract time segment from features

visualize_segment(segment_data, output_path)
    # Create multi-panel visualization
    # Panels: waveform, logmel, PCEN

visualize_segments_for_class(class_name, split, max_segments)
    # Batch visualization for a class
```

**Output**: Multi-panel plots showing waveform + spectrograms

→ **[Visualization](Visualization)** for details

## Data Flow

### Training Pipeline

```
┌──────────────────────────────────────────────────────────────┐
│                    TRAINING DATA FLOW                        │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  1. Offline (Run Once)                                       │
│     .wav files → preprocess.py → .npy feature arrays        │
│                                                              │
│  2. DataModule Setup                                         │
│     Annotations → ann_service.py → Parsed events            │
│     Events → PrototypeDynamicArrayDataSet                   │
│                                                              │
│  3. Episode Sampling (Each Iteration)                        │
│     Sample N classes → Sample K+Q examples per class        │
│     Load .npy arrays → Extract segments → Create batch      │
│                                                              │
│  4. Training Step                                            │
│     Batch → Encoder → Embeddings                            │
│     Support embeddings → Prototypes                         │
│     Query embeddings + Prototypes → Distances               │
│     Distances → Loss → Backprop                             │
│                                                              │
│  5. Logging                                                  │
│     Metrics → MLflow → outputs/mlflow_experiments/          │
│     Checkpoints → outputs/checkpoints/                      │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

### Inference Pipeline

```
┌──────────────────────────────────────────────────────────────┐
│                    INFERENCE DATA FLOW                       │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  1. Load Model                                               │
│     Checkpoint → LightningModule.load_from_checkpoint        │
│                                                              │
│  2. Build Prototypes                                         │
│     5 labeled examples → Encoder → Mean → Prototype_pos     │
│     N unlabeled examples → Encoder → Mean → Prototype_neg   │
│                                                              │
│  3. Sliding Window                                           │
│     For each window in audio:                                │
│       Extract segment → Load .npy → Get features            │
│       Features → Encoder → Embedding                        │
│       Distance(embedding, prototypes) → Score               │
│                                                              │
│  4. Post-Processing                                          │
│     Scores → Threshold → Binary predictions                 │
│     Predictions → Merge events → Onset/Offset times         │
│                                                              │
│  5. Output                                                   │
│     Events → CSV file (Audiofilename, Starttime, Endtime)   │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

## Key Design Patterns

### 1. Modular Architectures

Each architecture is self-contained in its own module:
- ✅ Easy to add new architectures
- ✅ Clean separation of concerns
- ✅ Architecture-specific configs

### 2. PyTorch Lightning Integration

Benefits:
- Automatic GPU/distributed training
- Standardized training loop
- Built-in checkpointing and logging
- Easy multi-GPU scaling

### 3. Hydra Configuration

Benefits:
- Compose configs from multiple files
- Override any parameter via CLI
- Type checking and validation
- Experiment tracking

### 4. Pre-computed Features

Benefits:
- Faster training (no on-the-fly STFT)
- Consistent preprocessing
- Easy to switch feature types
- Trade-off: More disk space

### 5. Episodic Training

Benefits:
- Meta-learning for few-shot scenarios
- Realistic evaluation during training
- Prevents overfitting to specific classes

## File Naming Conventions

### Checkpoints

```
{arch_name}_{epoch:03d}_{val_acc:.4f}.ckpt
```

Example: `v1_050_0.8234.ckpt`

### Feature Arrays

```
{audio_filename}_{feature_type}.npy
```

Examples:
- `BV_file1_logmel.npy`
- `BV_file1_pcen.npy`

### MLflow Experiments

```
outputs/mlflow_experiments/{exp_name}/
```

Example: `outputs/mlflow_experiments/v1_pcen_final/`

## Adding New Components

### Adding a New Architecture

1. Create directory: `archs/v4/`
2. Implement:
   - `arch.py` - Model architecture
   - `lightning_module.py` - Training logic
3. Create config: `conf/arch/v4.yaml`
4. Use: `g5 train v4 --exp-name my_exp`

### Adding a New Feature Type

1. Implement extraction in `preprocessing/preprocess.py`
2. Add to `feature_export.py`
3. Update `datamodule.py` to load new features
4. Add to config: `features.feature_types`

### Adding a New Metric

1. Implement in `utils/metrics.py`
2. Add to `LightningModule.validation_step()`
3. Log to MLflow in `training_step()`

## Related Pages

- **[CLI Reference](CLI-Reference)** - Command usage
- **[Configuration](Configuration)** - Config system
- **[Workflow](Workflow)** - End-to-end pipeline
- **[Training Guide](Training-Guide)** - How to train

---

*This modular structure makes it easy to understand, extend, and maintain the codebase while supporting multiple architectures and configurations.*
