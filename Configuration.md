# Configuration

This project uses [Hydra](https://hydra.cc/) for flexible configuration management. All configuration files are in the `conf/` directory and can be overridden via command-line arguments.

## Configuration System Overview

### Hydra Benefits

- **Composition**: Combine multiple config files
- **Override**: Change parameters via CLI without editing files
- **Type Safety**: Automatic type checking
- **Hierarchical**: Organize configs in groups

### Configuration Files

```
conf/
├── config.yaml              # Main configuration
├── arch/
│   ├── v1.yaml              # V1 architecture config
│   ├── v2.yaml              # V2 architecture config
│   └── v3.yaml              # V3 architecture config
├── callbacks/
│   └── default.yaml         # PyTorch Lightning callbacks
├── logger/
│   └── mlflow.yaml          # MLflow logging config
└── trainer/
    └── default.yaml         # Lightning trainer config
```

## Main Configuration (`config.yaml`)

### Path Configuration

```yaml
path:
  root_dir: /data/msc-proj
  train_dir: /data/msc-proj/Training_Set
  eval_dir: /data/msc-proj/Validation_Set_DSAI_2025_2026
  test_dir: /data/msc-proj/Evaluation_Set_DSAI_2025_2026
```

**Parameters**:
- `root_dir`: Base directory for all data
- `train_dir`: Training set directory (5 folders: BV, HT, JD, MT, WMW)
- `eval_dir`: Validation set directory (3 folders: ME, PB, PB24)
- `test_dir`: Evaluation set directory (3 folders: HB, PW, RD)

### Feature Configuration

```yaml
features:
  sr: 22050                  # Sample rate (Hz)
  n_fft: 1024                # FFT window size
  n_mels: 128                # Number of mel frequency bins
  hop_mel: 256               # Hop length for mel spectrogram
  f_min: 50                  # Minimum frequency (Hz)
  f_max: 11025               # Maximum frequency (Hz)
  feature_types: logmel      # Feature type(s): logmel, pcen, or logmel@pcen
```

**Parameters**:
| Parameter | Description | Default | Range |
|-----------|-------------|---------|-------|
| `sr` | Audio sample rate | 22050 Hz | 8000-48000 |
| `n_fft` | FFT window size | 1024 | 512-4096 |
| `n_mels` | Mel filterbank bins | 128 | 40-256 |
| `hop_mel` | STFT hop length | 256 | 128-512 |
| `f_min` | Min frequency | 50 Hz | 0-500 |
| `f_max` | Max frequency | 11025 Hz | sr/2 |
| `feature_types` | Feature extraction | logmel | logmel, pcen, logmel@pcen |

### Training Parameters

```yaml
train_param:
  seg_len: 0.2               # Segment length (seconds)
  hop_seg: 0.05              # Segment hop (seconds)
  k_way: 10                  # N-way (classes per episode)
  n_shot: 5                  # K-shot (support examples per class)
  n_query: 5                 # Query examples per class
  lr: 0.001                  # Learning rate
  num_episodes: 2000         # Episodes per epoch
  negative_train_contrast: true  # Use negative sampling
```

**Parameters**:
| Parameter | Description | Default | Notes |
|-----------|-------------|---------|-------|
| `seg_len` | Audio segment length (sec) | 0.2 | 200ms segments |
| `hop_seg` | Sliding window hop (sec) | 0.05 | 50ms overlap |
| `k_way` | Classes per episode (N-way) | 10 | 5-15 typical |
| `n_shot` | Support samples per class | 5 | Must match test time |
| `n_query` | Query samples per class | 5 | For gradient signal |
| `lr` | Learning rate | 0.001 | AdamW optimizer |
| `num_episodes` | Training episodes/epoch | 2000 | More = better coverage |
| `negative_train_contrast` | Enable negative sampling | true | Improves performance |

### Evaluation Parameters

```yaml
eval_param:
  seg_len: 0.2               # Segment length (seconds)
  hop_seg: 0.05              # Segment hop (seconds)
  samples_neg: 150           # Number of negative samples
  k_way: 10                  # Classes per episode
  n_shot: 5                  # Support examples
  n_query: 5                 # Query examples
  num_episodes: 200          # Validation episodes (fewer than training)
```

### Runtime Configuration

```yaml
runtime:
  device: auto               # Device: auto, cpu, cuda, mps
  num_workers: 4             # DataLoader workers
  log_dir: outputs/logs      # Logging directory
  ckpt_dir: outputs/checkpoints  # Checkpoint directory
```

**Parameters**:
| Parameter | Description | Default | Options |
|-----------|-------------|---------|---------|
| `device` | Compute device | auto | auto, cpu, cuda, mps |
| `num_workers` | DataLoader workers | 4 | 0-16 (depends on CPU) |
| `log_dir` | Log output directory | outputs/logs | Any path |
| `ckpt_dir` | Checkpoint directory | outputs/checkpoints | Any path |

## Architecture Configurations

### V1 Configuration (`arch/v1.yaml`)

```yaml
# @package _global_

arch:
  name: v1

  model:
    encoder_type: resnet
    embedding_dim: 2048
    distance: euclidean        # euclidean or cosine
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
    load_weight_from: null     # Path to checkpoint

  augmentation:
    enabled: false
```

**Key V1 Settings**:
- **Encoder**: ResNet-style with 3 BasicBlocks
- **Embedding**: 2048 dimensions
- **Distance**: Fixed Euclidean
- **Epochs**: 200 (longer training)
- **Scheduler**: StepLR with γ=0.65

### V2 Configuration (`arch/v2.yaml`)

```yaml
# @package _global_

arch:
  name: v2

  model:
    encoder_type: resnet_attention
    embedding_dim: 1024         # Smaller than V1
    distance: learnable         # MLP-based distance
    channels: [32, 64, 128, 256]
    dropout: 0.1
    attention:
      channel_attention: true
      temporal_attention: true

  training:
    max_epochs: 50              # Fewer epochs than V1
    learning_rate: 0.001
    weight_decay: 1e-4
    optimizer: adamw
    scheduler: cosine           # Cosine annealing
    gradient_clip_val: 1.0      # Gradient clipping

  augmentation:
    enabled: true
    spec_augment:
      time_mask_pct: 0.15       # 15% time masking
      freq_mask_pct: 0.15       # 15% frequency masking
      n_time_masks: 2
      n_freq_masks: 2
    gaussian_noise:
      enabled: true
      std: 0.01
      prob: 0.3                 # 30% probability
```

**Key V2 Settings**:
- **Encoder**: ResNet + Channel/Temporal Attention
- **Embedding**: 1024 dimensions (memory efficient)
- **Distance**: Learnable MLP
- **Epochs**: 50 (faster convergence with augmentation)
- **Scheduler**: CosineAnnealingLR
- **Augmentation**: SpecAugment + Gaussian noise

### V3 Configuration (`arch/v3.yaml`)

```yaml
# @package _global_

arch:
  name: v3

  model:
    encoder_type: transformer
    patch_size: 16
    embed_dim: 384
    depth: 12
    num_heads: 6
    mlp_ratio: 4.0
    dropout: 0.1
    pooling: cls               # cls or mean

  training:
    max_epochs: 50
    learning_rate: 0.0005      # Lower LR for transformer
    weight_decay: 0.05         # Higher weight decay
    optimizer: adamw
    scheduler: cosine
    warmup_epochs: 5
    gradient_clip_val: 1.0
```

**Key V3 Settings**:
- **Encoder**: Audio Spectrogram Transformer (AST)
- **Patch Size**: 16×16 patches
- **Transformer**: 12 layers, 6 heads
- **Pooling**: CLS token or mean pooling
- **Warmup**: 5 epochs learning rate warmup

## Overriding Configuration

### Via Command Line

```bash
# Override single parameter
g5 train v1 --exp-name my_exp arch.training.learning_rate=0.0005

# Override multiple parameters
g5 train v1 --exp-name my_exp \
    arch.training.max_epochs=100 \
    arch.training.learning_rate=0.0005 \
    train_param.k_way=5

# Change feature type
g5 train v1 --exp-name my_exp features.feature_types=pcen

# Use different architecture config
g5 train v2 --exp-name my_exp
```

### Hydra Override Syntax

| Syntax | Example | Description |
|--------|---------|-------------|
| `path.to.param=value` | `lr=0.001` | Set parameter |
| `+path.to.param=value` | `+new_param=123` | Add new parameter |
| `~path.to.param` | `~dropout` | Remove parameter |
| `path=[a,b,c]` | `channels=[64,128,256]` | Set list |

### Common Override Examples

**Change episode configuration**:
```bash
g5 train v1 --exp-name few_way \
    train_param.k_way=5 \
    train_param.n_shot=3 \
    train_param.n_query=10
```

**Modify learning rate schedule**:
```bash
g5 train v1 --exp-name custom_lr \
    arch.training.learning_rate=0.0005 \
    arch.training.scheduler_step_size=20 \
    arch.training.scheduler_gamma=0.5
```

**Change model architecture**:
```bash
g5 train v1 --exp-name bigger_model \
    arch.model.embedding_dim=4096 \
    arch.model.dropout=0.2
```

**Enable augmentation for V1**:
```bash
g5 train v1 --exp-name v1_augmented \
    arch.augmentation.enabled=true \
    +arch.augmentation.spec_augment.time_mask_pct=0.1
```

## PyTorch Lightning Configuration

### Callbacks (`callbacks/default.yaml`)

```yaml
callbacks:
  model_checkpoint:
    dirpath: ${runtime.ckpt_dir}
    filename: "${arch.name}_{epoch:03d}_{val_acc:.4f}"
    monitor: val_acc
    mode: max
    save_top_k: 3
    save_last: true

  early_stopping:
    monitor: val_loss
    patience: 20
    mode: min

  learning_rate_monitor:
    logging_interval: epoch
```

### Trainer (`trainer/default.yaml`)

```yaml
trainer:
  accelerator: ${runtime.device}
  max_epochs: ${arch.training.max_epochs}
  gradient_clip_val: ${arch.training.gradient_clip_val}
  log_every_n_steps: 50
  check_val_every_n_epoch: 1
  deterministic: true
```

### Logger (`logger/mlflow.yaml`)

```yaml
logger:
  mlflow:
    experiment_name: ${exp_name}
    tracking_uri: outputs/mlflow_experiments/${exp_name}/mlruns
    tags:
      architecture: ${arch.name}
      k_way: ${train_param.k_way}
      n_shot: ${train_param.n_shot}
```

## Environment Variables

Can be used in config files with `${oc.env:VAR_NAME,default}`:

```yaml
path:
  root_dir: ${oc.env:DATA_ROOT,/data/msc-proj}
```

**Useful environment variables**:
```bash
export DATA_ROOT=/path/to/data
export CUDA_VISIBLE_DEVICES=0
export MLFLOW_TRACKING_URI=http://localhost:5000
```

## Configuration Best Practices

### 1. Use Config Groups

Keep architecture-specific settings in separate files:
- ✅ `arch/v1.yaml`, `arch/v2.yaml`
- ❌ One huge config file

### 2. Override for Experiments

Don't edit config files for experiments:
```bash
# Good
g5 train v1 --exp-name exp1 arch.training.lr=0.0005

# Bad (editing config.yaml)
vim conf/config.yaml  # Don't do this
```

### 3. Use Meaningful Experiment Names

```bash
# Good
g5 train v1 --exp-name v1_pcen_lr0.0005_kway5

# Bad
g5 train v1 --exp-name test123
```

### 4. Document Custom Configs

Create new config files for complex experiments:
```yaml
# conf/arch/v1_custom.yaml
defaults:
  - v1

arch:
  model:
    embedding_dim: 4096
  training:
    learning_rate: 0.0005
```

## Viewing Current Configuration

### During Training

Hydra automatically prints the configuration at the start of training:

```bash
g5 train v1 --exp-name my_exp
# Outputs full merged configuration
```

### Inspecting Config Files

```bash
# View main config
cat conf/config.yaml

# View architecture config
cat conf/arch/v1.yaml

# View all configs
find conf/ -name "*.yaml" -exec echo "--- {} ---" \; -exec cat {} \;
```

## Troubleshooting

### Issue: Config override not working

**Solution**: Check the parameter path
```bash
# Wrong
g5 train v1 --exp-name test learning_rate=0.001

# Correct
g5 train v1 --exp-name test arch.training.learning_rate=0.001
```

### Issue: Type mismatch error

**Solution**: Ensure correct type
```bash
# Wrong (string instead of float)
k_way="5"

# Correct
train_param.k_way=5
```

### Issue: Config file not found

**Solution**: Ensure you're in the project root
```bash
cd /path/to/uhh_project_dsai
g5 train v1 --exp-name test
```

## Related Pages

- **[CLI Reference](CLI-Reference)** - Command-line usage
- **[Training Guide](Training-Guide)** - How to train models
- **[V1 Architecture](V1-Architecture)** - V1 config details
- **[V2 Architecture](V2-Architecture)** - V2 config details
- **[V3 Architecture](V3-Architecture)** - V3 config details

## References

- **[Hydra Documentation](https://hydra.cc/docs/intro/)** - Official Hydra docs
- **[PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)** - Lightning docs
- **[MLflow](https://mlflow.org/docs/latest/index.html)** - MLflow docs

---

*Hydra configuration provides flexible, composable, and type-safe configuration management for machine learning experiments.*
