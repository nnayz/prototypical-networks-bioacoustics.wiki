# Workflow

This page provides a complete end-to-end workflow guide from installation to evaluation.

## Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    COMPLETE WORKFLOW                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Setup                                                       │
│     Install → Configure paths → Verify data                    │
│                                                                 │
│  2. Feature Extraction (Run Once)                               │
│     Audio files → Log-mel/PCEN → .npy arrays                   │
│                                                                 │
│  3. Training                                                    │
│     Episodes → Model → Checkpoints → Logs                      │
│                                                                 │
│  4. Evaluation                                                  │
│     Checkpoint → Test set → Predictions → Metrics              │
│                                                                 │
│  5. Analysis                                                    │
│     MLflow → Visualizations → Results                          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Step-by-Step Guide

### Phase 1: Setup

#### 1.1 Install Dependencies

```bash
# Clone repository
git clone git@github.com:nnayz/uhh_project_dsai.git
cd uhh_project_dsai

# Install dependencies
uv sync

# Activate virtual environment
source .venv/bin/activate
```

→ **[Installation](Installation)** for detailed setup instructions

#### 1.2 Configure Data Paths

Edit `conf/config.yaml` if your data is in a different location:

```yaml
path:
  root_dir: /your/data/path
  train_dir: /your/data/path/Training_Set
  eval_dir: /your/data/path/Validation_Set_DSAI_2025_2026
  test_dir: /your/data/path/Evaluation_Set_DSAI_2025_2026
```

#### 1.3 Verify Data

```bash
# List data directories
g5 list-data-dir --type all

# Expected output:
# Training directories:
#   /data/msc-proj/Training_Set/BV
#   /data/msc-proj/Training_Set/HT
#   /data/msc-proj/Training_Set/JD
#   /data/msc-proj/Training_Set/MT
#   /data/msc-proj/Training_Set/WMW
# ...

# List audio files
g5 list-all-audio-files
```

### Phase 2: Feature Extraction

Feature extraction is a **one-time offline process** that pre-computes spectrograms for faster training.

#### 2.1 Export Features

```bash
# Export both logmel and PCEN features
g5 export-features --split all --type logmel@pcen

# This creates .npy files next to each .wav:
#   audio.wav
#   audio_logmel.npy  (created)
#   audio_pcen.npy    (created)
```

**Time estimate**: ~10-30 minutes depending on dataset size

**Output**: `.npy` files next to each `.wav` file

#### 2.2 Verify Features

```bash
# Check that all features exist
g5 check-features --split all --type logmel@pcen

# Expected output:
# ✓ All logmel features found
# ✓ All pcen features found
```

→ **[Feature Extraction](Feature-Extraction)** for technical details

### Phase 3: Training

#### 3.1 Start Training

```bash
# Basic training with V1 architecture
g5 train v1 --exp-name my_first_experiment

# Training with custom parameters
g5 train v1 --exp-name custom_exp \
    arch.training.learning_rate=0.0005 \
    train_param.k_way=5

# Training with V2 (enhanced architecture)
g5 train v2 --exp-name v2_experiment

# Training with V4 (EfficientNet-B1)
g5 train v4 --exp-name v4_experiment

# Training with PCEN features
g5 train v1 --exp-name pcen_exp \
    features.feature_types=pcen
```

**Time estimate**:
- V1: ~3-4 hours (200 epochs)
- V2: ~4-5 hours (50 epochs)
- V3: ~5-6 hours (50 epochs)
- V4: ~2-3 hours (200 epochs)

→ **[Training Guide](Training-Guide)** for detailed training instructions

#### 3.2 Monitor Training

**Option A: Watch console output**

```bash
# Training prints metrics every N steps
Epoch 1/200: 100%|████████| 2000/2000 [12:34<00:00, 2.64it/s]
train_loss: 1.234, train_acc: 0.456
val_loss: 1.123, val_acc: 0.478
```

**Option B: MLflow UI**

```bash
# In a separate terminal
mlflow ui --backend-store-uri outputs/mlflow_experiments/my_first_experiment/mlruns

# Open browser to http://localhost:5000
```

MLflow shows:
- Training/validation curves
- Hyperparameters
- Model checkpoints
- System metrics

→ **[Evaluation Metrics](Evaluation-Metrics)** for metric explanations

#### 3.3 Checkpoints

Checkpoints are automatically saved to:

```
outputs/mlflow_experiments/{exp_name}/checkpoints/
├── last.ckpt                    # Latest epoch
├── v1_050_0.8234.ckpt           # Best checkpoints
└── v1_100_0.8567.ckpt           # (top-3 by val_acc)
```

### Phase 4: Testing

#### 4.1 Test a Checkpoint

```bash
# Test the last checkpoint
g5 test outputs/mlflow_experiments/my_first_experiment/checkpoints/last.ckpt

# Test a specific checkpoint
g5 test outputs/mlflow_experiments/my_first_experiment/checkpoints/v1_050_0.8234.ckpt

# Test with different episode configuration
g5 test outputs/mlflow_experiments/my_first_experiment/checkpoints/last.ckpt \
    train_param.k_way=5
```

**Output**: Test metrics printed to console and logged to MLflow

#### 4.2 Generate Predictions

Testing automatically generates predictions, or you can run inference:

```bash
# Predictions saved to CSV
# Format: Audiofilename,Starttime,Endtime,Score
```

### Phase 5: Evaluation

#### 5.1 Evaluate with DCASE Metrics

```bash
# Evaluate predictions on validation set
g5 evaluate --pred predictions.csv --dataset val

# Evaluate on test set
g5 evaluate --pred predictions.csv --dataset test

# Custom thresholds
g5 evaluate --pred predictions.csv \
    --dtc-threshold 0.3 \
    --cttc-threshold 0.1
```

**Metrics computed**:
- F1-Score (primary metric)
- Precision
- Recall
- PSDS (optional)

→ **[Post-Processing](Post-Processing)** for threshold optimization

#### 5.2 Analyze Results

**MLflow UI**:
- Compare multiple experiments
- View learning curves
- Check hyperparameter impact

**Visualizations**:
```bash
# Visualize audio segments
g5 viz-segments --split val --max-segments 10 --output-dir visualizations
```

→ **[Visualization](Visualization)** for details

### Phase 6: Iteration

#### 6.1 Hyperparameter Tuning

```bash
# Try different learning rates
g5 train v1 --exp-name lr_0.0005 arch.training.learning_rate=0.0005
g5 train v1 --exp-name lr_0.001 arch.training.learning_rate=0.001
g5 train v1 --exp-name lr_0.002 arch.training.learning_rate=0.002

# Compare in MLflow UI
```

#### 6.2 Architecture Comparison

```bash
# Train all architectures
g5 train v1 --exp-name v1_baseline
g5 train v2 --exp-name v2_enhanced
g5 train v3 --exp-name v3_transformer
g5 train v4 --exp-name v4_efficientnet

# Compare results in MLflow
```

→ **[Architecture Overview](Architecture-Overview)** for comparison

## Common Workflows

### Workflow 1: Quick Experiment

For rapid iteration:

```bash
# 1. Use pre-computed features (already done)

# 2. Train with fewer episodes
g5 train v1 --exp-name quick_test \
    train_param.num_episodes=500 \
    arch.training.max_epochs=50

# 3. Test immediately
g5 test outputs/mlflow_experiments/quick_test/checkpoints/last.ckpt
```

### Workflow 2: Full Training Run

For best results:

```bash
# 1. Export features (if not done)
g5 export-features --split all --type logmel@pcen

# 2. Full training
g5 train v1 --exp-name full_run \
    features.feature_types=pcen

# 3. Test best checkpoint
g5 test outputs/mlflow_experiments/full_run/checkpoints/v1_XXX_0.YYYY.ckpt

# 4. Evaluate
g5 evaluate --pred predictions.csv --dataset val
```

### Workflow 3: Architecture Search

Compare all architectures:

```bash
# Train V1, V2, V3, V4 in parallel (separate terminals or tmux)
g5 train v1 --exp-name arch_v1
g5 train v2 --exp-name arch_v2
g5 train v3 --exp-name arch_v3
g5 train v4 --exp-name arch_v4

# Compare in MLflow UI
mlflow ui --backend-store-uri outputs/mlflow_experiments/

# Test all
for exp in arch_v1 arch_v2 arch_v3 arch_v4; do
    g5 test outputs/mlflow_experiments/${exp}/checkpoints/last.ckpt
done
```

### Workflow 4: Feature Comparison

Test logmel vs PCEN:

```bash
# Ensure both features are exported
g5 check-features --type logmel@pcen

# Train with logmel
g5 train v1 --exp-name feat_logmel \
    features.feature_types=logmel

# Train with PCEN
g5 train v1 --exp-name feat_pcen \
    features.feature_types=pcen

# Compare results
```

## Best Practices

### 1. Experiment Naming

Use descriptive names:

```bash
# Good
g5 train v1 --exp-name v1_pcen_lr0.001_kway10

# Bad
g5 train v1 --exp-name test123
```

### 2. Version Control

Commit code before experiments:

```bash
git add -A
git commit -m "experiment: testing new learning rate"
git tag exp_v1_lr0.001
```

### 3. Feature Extraction

Only run once per dataset:

```bash
# Check first
g5 check-features

# Only export if missing
g5 export-features --split all
```

### 4. Checkpoint Management

Keep only best checkpoints:

```bash
# MLflow saves top-3 automatically
# Delete old experiments to save space
rm -rf outputs/mlflow_experiments/old_experiment/
```

### 5. Monitoring

Always monitor training:

```bash
# Start MLflow UI before training
mlflow ui --backend-store-uri outputs/mlflow_experiments/my_exp/mlruns &

# Then train
g5 train v1 --exp-name my_exp
```

## Troubleshooting

### Issue: Out of memory during training

**Solutions**:
```bash
# Reduce episodes per epoch
g5 train v1 --exp-name test train_param.num_episodes=500

# Use smaller architecture
g5 train v1 --exp-name test  # Instead of V2/V3
g5 train v4 --exp-name test  # V4 is also memory efficient

# Reduce batch size implicitly via k_way
g5 train v1 --exp-name test train_param.k_way=5
```

### Issue: Training very slow

**Solutions**:
```bash
# Ensure features are pre-computed
g5 check-features

# Use fewer workers if CPU-bound
runtime.num_workers=2

# Use GPU if available
CUDA_VISIBLE_DEVICES=0 g5 train v1 --exp-name test
```

### Issue: Poor validation performance

**Potential causes**:
1. **Overfitting**: Reduce epochs or add regularization
2. **Underfitting**: Train longer or increase model capacity
3. **Wrong hyperparameters**: Try learning rate tuning
4. **Data issues**: Verify features were exported correctly

**Debug steps**:
```bash
# 1. Check training metrics
# If train_acc is high but val_acc is low → overfitting

# 2. Visualize data
g5 viz-segments --split train

# 3. Try simpler model
g5 train v1 --exp-name debug arch.model.dropout=0.2
```

## Timeline Estimate

Typical project timeline:

| Phase | Time | Notes |
|-------|------|-------|
| Setup | 30 min | Installation + data verification |
| Feature extraction | 30 min | One-time process |
| First training (V1) | 3-4 hours | Baseline model |
| Hyperparameter search | 1-2 days | Multiple runs |
| Architecture comparison | 2-3 days | V1, V2, V3, V4 |
| Analysis & reporting | 1 day | Results, visualizations |
| **Total** | ~4-5 days | For complete project |

## Related Pages

- **[Installation](Installation)** - Setup guide
- **[CLI Reference](CLI-Reference)** - Command details
- **[Training Guide](Training-Guide)** - Training best practices
- **[Configuration](Configuration)** - Parameter reference
- **[Evaluation Metrics](Evaluation-Metrics)** - Metric explanations

---

*This workflow guides you from installation to final results, following machine learning best practices for reproducible experiments.*
