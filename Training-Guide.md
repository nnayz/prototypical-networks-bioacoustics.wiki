# Training Guide

This page provides a comprehensive guide to training prototypical networks for few-shot bioacoustic event detection.

## Quick Start

### Prerequisites

1. **Environment Setup**
   ```bash
   # Install dependencies
   uv sync
   source .venv/bin/activate
   ```

2. **Data Preparation**
   ```bash
   # Verify data directories
   g5 list-data-dir --type all
   ```

3. **Feature Extraction** (one-time, ~10-30 minutes)
   ```bash
   # Export pre-computed features
   g5 export-features --split all --type logmel@pcen

   # Verify features exist
   g5 check-features --split all --type logmel@pcen
   ```

### Basic Training

```bash
# Train V1 (ResNet baseline)
g5 train v1 --exp-name my_first_experiment

# Train V2 (ResNet + Attention)
g5 train v2 --exp-name v2_experiment

# Train V3 (Transformer)
g5 train v3 --exp-name v3_experiment

# Train V4 (EfficientNet-B1)
g5 train v4 --exp-name v4_experiment
```

**Expected Output**:
```
Epoch 1/200:  100%|███████████| 2000/2000 [12:34<00:00, 2.64it/s]
train_loss: 1.234, train_acc: 0.456
val_loss: 1.123, val_acc: 0.478
Saved checkpoint: outputs/.../checkpoints/v1_001_0.478.ckpt
```

## Training Parameters

### Episode Configuration

Control the N-way K-shot setup:

```yaml
train_param:
  k_way: 10          # Number of classes per episode (N-way)
  n_shot: 5          # Support examples per class (K-shot)
  n_query: 5         # Query examples per class
  num_episodes: 2000 # Episodes per epoch
```

**Override via CLI**:
```bash
# Train with 5-way 3-shot
g5 train v1 --exp-name 5way_3shot \
    train_param.k_way=5 \
    train_param.n_shot=3
```

**Trade-offs**:
- **Larger k_way** (10 vs 5): Harder episodes, better generalization
- **Larger n_shot** (5 vs 3): More support examples, easier task
- **More episodes** (2000 vs 1000): Better coverage, longer epochs

### Learning Rate

Critical hyperparameter for convergence:

**V1 Default**:
```yaml
arch.training.learning_rate: 0.001  # Base LR
arch.training.scheduler: step       # StepLR scheduler
arch.training.scheduler_step_size: 10
arch.training.scheduler_gamma: 0.65
```

**V2/V3 Default**:
```yaml
arch.training.learning_rate: 0.001  # Base LR
arch.training.scheduler: cosine     # CosineAnnealingLR
arch.training.warmup_epochs: 5      # V3 only
```

**V4 Default** (same as V1):
```yaml
arch.training.learning_rate: 0.001  # Base LR
arch.training.scheduler: step       # StepLR scheduler
arch.training.scheduler_step_size: 10
arch.training.scheduler_gamma: 0.65
```

**Tuning LR**:
```bash
# Lower LR for stability
g5 train v1 --exp-name lr_low \
    arch.training.learning_rate=0.0005

# Higher LR for faster convergence
g5 train v1 --exp-name lr_high \
    arch.training.learning_rate=0.002
```

**Signs of Issues**:
- **LR too high**: Loss oscillates, training unstable
- **LR too low**: Slow convergence, plateaus early

### Epochs

Number of training iterations:

| Architecture | Default Epochs | Typical Range |
|-------------|---------------|---------------|
| V1 | 200 | 100-300 |
| V2 | 50 | 30-100 |
| V3 | 50 | 50-150 |
| V4 | 200 | 100-300 |

```bash
# Train V1 for fewer epochs (faster)
g5 train v1 --exp-name quick \
    arch.training.max_epochs=100

# Train V2 for more epochs
g5 train v2 --exp-name long \
    arch.training.max_epochs=100
```

### Dropout

Regularization to prevent overfitting:

```bash
# Increase dropout for regularization
g5 train v1 --exp-name dropout_high \
    arch.model.dropout=0.2

# Decrease dropout if underfitting
g5 train v2 --exp-name dropout_low \
    arch.model.dropout=0.05
```

**Typical Values**: 0.05 - 0.2

## Architecture-Specific Training

### Training V1 (ResNet Baseline)

**Best Practices**:
- Train for 200 epochs (longer convergence)
- Use StepLR scheduler with γ=0.65
- Monitor for overfitting after epoch 150

**Example**:
```bash
g5 train v1 --exp-name v1_best \
    arch.training.max_epochs=200 \
    arch.training.learning_rate=0.001 \
    train_param.k_way=10 \
    features.feature_types=pcen
```

**Expected Training Time**: ~3-4 hours on GPU

### Training V2 (ResNet + Attention)

**Best Practices**:
- Use data augmentation (enabled by default)
- Train for 50 epochs (faster convergence)
- Use CosineAnnealingLR
- Monitor attention weights for interpretability

**Example**:
```bash
g5 train v2 --exp-name v2_best \
    arch.training.max_epochs=50 \
    arch.augmentation.enabled=true \
    arch.augmentation.spec_augment.time_mask_pct=0.15 \
    arch.augmentation.spec_augment.freq_mask_pct=0.15
```

**Expected Training Time**: ~4-5 hours on GPU

**Augmentation Tuning**:
```bash
# Stronger augmentation
g5 train v2 --exp-name v2_strong_aug \
    arch.augmentation.spec_augment.time_mask_pct=0.2 \
    arch.augmentation.spec_augment.freq_mask_pct=0.2 \
    arch.augmentation.gaussian_noise.std=0.02

# Disable augmentation (for debugging)
g5 train v2 --exp-name v2_no_aug \
    arch.augmentation.enabled=false
```

### Training V3 (Transformer)

**Best Practices**:
- Use LR warmup (5 epochs)
- Lower learning rate (0.0005 vs 0.001)
- Higher weight decay (0.05)
- Gradient clipping (1.0)
- Monitor attention maps

**Example**:
```bash
g5 train v3 --exp-name v3_best \
    arch.training.max_epochs=50 \
    arch.training.learning_rate=0.0005 \
    arch.training.warmup_epochs=5 \
    arch.training.weight_decay=0.05
```

**Expected Training Time**: ~5-6 hours on GPU

**Pooling Strategy**:
```bash
# Use mean pooling instead of CLS token
g5 train v3 --exp-name v3_mean \
    arch.model.pooling=mean
```

### Training V4 (EfficientNet-B1)

**Best Practices**:
- Train for 200 epochs (same as V1)
- Use StepLR scheduler with γ=0.65
- Use PCEN features (best V1 configuration)
- Use CSV negative annotations
- Monitor F-measure on validation set

**Example**:
```bash
g5 train v4 --exp-name v4_best \
    arch.training.max_epochs=200 \
    arch.training.learning_rate=0.001 \
    features.feature_types=pcen \
    train_param.use_csv_neg_annotations=true \
    train_param.k_way=15 \
    checkpoint.monitor=val/fmeasure
```

**Expected Training Time**: ~2-3 hours on GPU

**Note**: V4 outputs (checkpoints, MLflow runs) are stored in `/data/msc-proj/weights/` directory.

**EfficientNet Variants**:
```bash
# Use EfficientNet-B0 (smaller, faster)
g5 train v4 --exp-name v4_b0 \
    arch.model.encoder_model_name=efficientnet-b0

# Use EfficientNet-B2 (larger, more accurate)
g5 train v4 --exp-name v4_b2 \
    arch.model.encoder_model_name=efficientnet-b2
```

## Monitoring Training

### MLflow UI

Start MLflow UI to monitor metrics:

```bash
# In a separate terminal
mlflow ui --backend-store-uri outputs/mlflow_experiments/my_experiment/mlruns

# Open browser to http://localhost:5000
```

**What to Monitor**:
- **train_loss**: Should decrease steadily
- **train_acc**: Should increase to 60-80%
- **val_loss**: Should decrease (with some noise)
- **val_acc**: Primary metric (target: 40-50%)
- **Learning rate**: Check scheduler is working

### Console Output

Training prints progress every N steps:

```
Epoch 50/200:  100%|██████████| 2000/2000 [12:34<00:00, 2.64it/s]
train_loss: 0.523, train_acc: 0.823
val_loss: 0.689, val_acc: 0.456
Best val_acc: 0.478 (epoch 42)
Saved checkpoint: v1_050_0.456.ckpt
```

### TensorBoard (Optional)

PyTorch Lightning also logs to TensorBoard:

```bash
tensorboard --logdir outputs/mlflow_experiments/my_experiment/tensorboard
```

## Checkpointing

### Automatic Checkpoints

Checkpoints are saved automatically:

```
outputs/mlflow_experiments/{exp_name}/checkpoints/
├── last.ckpt                    # Latest epoch (always)
├── v1_050_0.8234.ckpt           # Top-3 checkpoints by val_acc
├── v1_100_0.8567.ckpt
└── v1_150_0.8723.ckpt
```

**Configuration**:
```yaml
callbacks:
  model_checkpoint:
    monitor: val_acc        # Metric to track
    mode: max               # Maximize val_acc
    save_top_k: 3           # Save top 3
    save_last: true         # Always save last
```

### Manual Checkpoint Saving

Control checkpointing frequency:

```bash
# Save every 10 epochs
g5 train v1 --exp-name checkpoint_freq \
    callbacks.model_checkpoint.every_n_epochs=10
```

### Loading from Checkpoint

Resume training or fine-tune:

```bash
# Resume from checkpoint
g5 train v1 --exp-name resume \
    arch.training.load_weight_from=outputs/.../checkpoints/last.ckpt

# Fine-tune with lower LR
g5 train v1 --exp-name finetune \
    arch.training.load_weight_from=outputs/.../v1_050_0.8234.ckpt \
    arch.training.learning_rate=0.0001
```

## Hyperparameter Tuning

### Grid Search

Systematically try different hyperparameters:

```bash
# Learning rates
for lr in 0.0005 0.001 0.002; do
    g5 train v1 --exp-name lr_${lr} \
        arch.training.learning_rate=${lr}
done

# Episode configurations
for k_way in 5 10 15; do
    g5 train v1 --exp-name kway_${k_way} \
        train_param.k_way=${k_way}
done
```

### Random Search

Try random combinations:

```python
import random
import subprocess

for trial in range(10):
    lr = random.uniform(0.0001, 0.003)
    dropout = random.uniform(0.05, 0.3)
    k_way = random.choice([5, 10, 15])

    cmd = f"""
    g5 train v1 --exp-name trial_{trial} \
        arch.training.learning_rate={lr} \
        arch.model.dropout={dropout} \
        train_param.k_way={k_way}
    """
    subprocess.run(cmd, shell=True)
```

### Key Hyperparameters to Tune

| Parameter | Default | Range | Impact |
|-----------|---------|-------|--------|
| `learning_rate` | 0.001 | 0.0001-0.003 | High |
| `k_way` | 10 | 5-15 | Medium |
| `dropout` | 0.1 | 0.05-0.3 | Medium |
| `embedding_dim` (V1) | 2048 | 512-4096 | Low |
| `num_episodes` | 2000 | 1000-3000 | Low |

## Feature Types

### Log-mel vs PCEN

```bash
# Train with log-mel features
g5 train v1 --exp-name logmel \
    features.feature_types=logmel

# Train with PCEN features
g5 train v1 --exp-name pcen \
    features.feature_types=pcen
```

**Differences**:
- **Log-mel**: Standard mel spectrogram with log scaling
- **PCEN**: Per-Channel Energy Normalization (robust to background noise)

**Recommendation**: Try both and compare validation performance

## Troubleshooting

### Issue: Out of Memory (OOM)

**Symptoms**: CUDA out of memory error

**Solutions**:
```bash
# Reduce episodes per epoch
g5 train v1 --exp-name oom_fix \
    train_param.num_episodes=1000

# Use smaller k_way
g5 train v1 --exp-name oom_fix \
    train_param.k_way=5

# Use V1 instead of V2/V3
g5 train v1 --exp-name v1_small
```

### Issue: Training Too Slow

**Symptoms**: < 1 it/s

**Solutions**:
```bash
# Check features are pre-computed
g5 check-features

# Reduce workers if CPU-bound
runtime.num_workers=2

# Use fewer episodes
train_param.num_episodes=1000
```

### Issue: Loss Not Decreasing

**Symptoms**: Loss plateaus or increases

**Possible Causes**:
1. **Learning rate too high**
   ```bash
   arch.training.learning_rate=0.0005
   ```

2. **Not enough training**
   ```bash
   arch.training.max_epochs=300
   ```

3. **Wrong features**
   ```bash
   # Check features are correct
   g5 check-features
   ```

### Issue: Overfitting

**Symptoms**: High train_acc, low val_acc

**Solutions**:
```bash
# Increase dropout
arch.model.dropout=0.2

# Enable augmentation (V2)
arch.augmentation.enabled=true

# Reduce model size (V1)
arch.model.embedding_dim=1024
```

### Issue: Underfitting

**Symptoms**: Low train_acc and val_acc

**Solutions**:
```bash
# Increase model capacity
arch.model.embedding_dim=4096

# Train longer
arch.training.max_epochs=300

# Increase learning rate
arch.training.learning_rate=0.002

# Use V2 or V3 (more capacity)
g5 train v2 --exp-name larger_model
```

## Best Practices

### 1. Start Simple

Begin with V1 baseline:
```bash
g5 train v1 --exp-name baseline
```

### 2. Iterate Systematically

Make one change at a time:
```bash
# First: Tune LR
g5 train v1 --exp-name lr_tuning arch.training.learning_rate=0.0005

# Then: Try different features
g5 train v1 --exp-name pcen_test features.feature_types=pcen

# Finally: Use better architecture
g5 train v2 --exp-name v2_best
```

### 3. Use Descriptive Names

```bash
# Good
g5 train v1 --exp-name v1_pcen_lr0.0005_kway10

# Bad
g5 train v1 --exp-name test123
```

### 4. Monitor Validation

Don't just look at training accuracy:
- **val_acc** is the true performance metric
- Early stopping based on val_loss prevents overfitting
- Compare multiple runs in MLflow

### 5. Save Configurations

Document what works:
```bash
# Create custom config for best settings
cp conf/arch/v1.yaml conf/arch/v1_best.yaml
# Edit v1_best.yaml with tuned hyperparameters
```

### 6. Version Control

Commit code before experiments:
```bash
git add -A
git commit -m "experiment: testing new learning rate"
git tag exp_v1_lr0.001
```

## Advanced Techniques

### Gradient Clipping

Prevent exploding gradients (V2/V3):
```bash
g5 train v2 --exp-name grad_clip \
    arch.training.gradient_clip_val=1.0
```

### Weight Decay

L2 regularization:
```bash
g5 train v1 --exp-name weight_decay \
    arch.training.weight_decay=1e-3
```

### Mixed Precision Training

Faster training (if GPU supports):
```bash
# Enable in trainer config
trainer.precision=16
```

## Multi-GPU Training

For multiple GPUs:

```bash
# Data parallel (recommended)
CUDA_VISIBLE_DEVICES=0,1 g5 train v1 --exp-name multigpu \
    trainer.accelerator=gpu \
    trainer.devices=2 \
    trainer.strategy=ddp
```

## Experiment Comparison

After training multiple experiments, compare in MLflow:

```bash
mlflow ui --backend-store-uri outputs/mlflow_experiments/

# In browser:
# 1. Select multiple runs
# 2. Click "Compare"
# 3. View metrics side-by-side
```

**What to Compare**:
- Final val_acc
- Training time
- Memory usage
- Convergence speed (epochs to best val_acc)

## Next Steps

After training:

1. **Test Model**
   ```bash
   g5 test outputs/.../checkpoints/best.ckpt
   ```

2. **Evaluate Metrics**
   ```bash
   g5 evaluate --pred predictions.csv --dataset val
   ```

3. **Visualize Results**
   ```bash
   g5 viz-segments --split val
   ```

## Related Pages

- **[CLI Reference](CLI-Reference)** - Complete command documentation
- **[Configuration](Configuration)** - All config parameters
- **[Architecture Overview](Architecture-Overview)** - Choose the right architecture
- **[Evaluation Metrics](Evaluation-Metrics)** - Understanding metrics
- **[Workflow](Workflow)** - End-to-end pipeline

---

*Follow these guidelines to train effective prototypical networks for few-shot bioacoustic event detection. Start simple, iterate systematically, and monitor validation performance.*
