# CLI Reference

Complete reference for the `g5` command-line interface.

## Installation

Make sure you have installed the package and activated the virtual environment:

```bash
uv sync && source .venv/bin/activate
```

## Available Commands

| Command | Description |
|---------|-------------|
| [`train`](#train) | Train a model using PyTorch Lightning |
| [`test`](#test) | Test a trained model checkpoint |
| [`export-features`](#export-features) | Export per-audio feature arrays (.npy files) |
| [`check-features`](#check-features) | Validate that feature arrays exist |
| [`evaluate`](#evaluate) | Evaluate predictions with DCASE metrics |
| [`list-data-dir`](#list-data-dir) | List data directories |
| [`list-all-audio-files`](#list-all-audio-files) | List all audio files |
| [`viz-segments`](#viz-segments) | Visualize audio segments |

---

## train

Train a model using PyTorch Lightning with Hydra configuration.

### Syntax

```bash
g5 train [ARCH] [OPTIONS] [OVERRIDES...]
```

### Arguments

| Argument | Description | Options | Default |
|----------|-------------|---------|---------|
| `ARCH` | Architecture to use | `v1`, `v2`, `v3`, `v4` | `v1` |
| `OVERRIDES` | Hydra config overrides | Any config path | - |

### Options

| Option | Description | Required |
|--------|-------------|----------|
| `--exp-name`, `-e` | Experiment name | **Yes** |

### Examples

```bash
# Basic training with V1
g5 train v1 --exp-name my_experiment

# Train V2 architecture
g5 train v2 --exp-name v2_experiment

# Train V3 architecture
g5 train v3 --exp-name v3_experiment

# Train V4 architecture (EfficientNet-B1)
g5 train v4 --exp-name v4_experiment

# Override hyperparameters
g5 train v1 --exp-name custom_lr \
    arch.training.learning_rate=0.0005

# Change episode configuration
g5 train v1 --exp-name few_way \
    train_param.k_way=5 \
    train_param.n_shot=3

# Multiple overrides
g5 train v1 --exp-name full_custom \
    arch.training.max_epochs=100 \
    arch.training.learning_rate=0.0005 \
    train_param.k_way=5 \
    train_param.n_shot=3 \
    train_param.num_episodes=1000

# Use different feature type
g5 train v1 --exp-name pcen_features \
    features.feature_types=pcen
```

### Common Overrides

| Override Path | Description | Default |
|---------------|-------------|---------|
| `arch.training.max_epochs` | Maximum training epochs | 200 (V1/V4), 50 (V2/V3) |
| `arch.training.learning_rate` | Learning rate | 0.001 |
| `arch.training.weight_decay` | Weight decay (L2 regularization) | 1e-4 |
| `train_param.k_way` | N-way (classes per episode) | 10 |
| `train_param.n_shot` | K-shot (support samples per class) | 5 |
| `train_param.num_episodes` | Episodes per epoch | 2000 |
| `features.feature_types` | Feature type(s) | `logmel` |
| `seed` | Random seed | 1234 |

→ **[Configuration](Configuration)** for all available config parameters

### Output Structure

```
outputs/mlflow_experiments/{exp_name}/
├── checkpoints/
│   ├── last.ckpt
│   ├── v1_001_0.7500.ckpt
│   └── v1_002_0.8000.ckpt
└── mlruns/
    └── ...  # MLflow tracking data
```

### Monitoring with MLflow

```bash
# View training logs
mlflow ui --backend-store-uri outputs/mlflow_experiments/my_experiment/mlruns

# Open http://localhost:5000 in browser
```

---

## test

Test a trained model checkpoint on the test set.

### Syntax

```bash
g5 test CHECKPOINT [OPTIONS] [OVERRIDES...]
```

### Arguments

| Argument | Description |
|----------|-------------|
| `CHECKPOINT` | Path to .ckpt file |
| `OVERRIDES` | Hydra config overrides |

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `--arch`, `-a` | Architecture type | `v1` |

### Examples

```bash
# Test the last checkpoint
g5 test outputs/mlflow_experiments/my_experiment/checkpoints/last.ckpt

# Test a specific epoch checkpoint
g5 test outputs/mlflow_experiments/my_experiment/checkpoints/v1_050_0.8500.ckpt

# Test V2 checkpoint
g5 test outputs/mlflow_experiments/v2_exp/checkpoints/last.ckpt --arch v2

# Test V4 checkpoint
g5 test outputs/mlflow_experiments/v4_exp/checkpoints/last.ckpt --arch v4

# Test with custom episode config
g5 test outputs/mlflow_experiments/my_experiment/checkpoints/last.ckpt \
    train_param.k_way=5
```

---

## export-features

Export per-audio feature arrays next to `.wav` files. This creates `.npy` files containing pre-computed log-mel or PCEN spectrograms.

### Syntax

```bash
g5 export-features [OPTIONS]
```

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `--split`, `-s` | Split to export | `all` |
| `--type`, `-t` | Feature type(s) | From config |
| `--force`, `-f` | Overwrite existing files | `false` |

### Split Options

| Value | Description |
|-------|-------------|
| `train` | Training set only |
| `val` | Validation set only |
| `test` | Evaluation/test set only |
| `all` | All splits |

### Feature Type Options

| Value | Description |
|-------|-------------|
| `logmel` | Log-mel spectrogram only |
| `pcen` | PCEN features only |
| `logmel@pcen` | Both log-mel and PCEN |

### Examples

```bash
# Export all features (default config)
g5 export-features

# Export all splits with both feature types
g5 export-features --split all --type logmel@pcen

# Export only training set
g5 export-features --split train

# Export only PCEN features
g5 export-features --type pcen

# Force overwrite existing files
g5 export-features --force
```

### Output

Creates files next to each `.wav`:

```
BV_file1.wav
BV_file1_logmel.npy    # Created by export-features
BV_file1_pcen.npy      # If using logmel@pcen
```

→ **[Feature Extraction](Feature-Extraction)** for technical details

---

## check-features

Validate that feature arrays exist for all audio files.

### Syntax

```bash
g5 check-features [OPTIONS]
```

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `--split`, `-s` | Split to check | `all` |
| `--type`, `-t` | Feature type(s) | From config |

### Examples

```bash
# Check all features
g5 check-features

# Check specific split
g5 check-features --split train

# Check both feature types
g5 check-features --type logmel@pcen
```

---

## evaluate

Evaluate predictions using DCASE baseline metrics with post-processing.

### Syntax

```bash
g5 evaluate [OPTIONS]
```

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `--pred` | Path to predictions CSV | Required |
| `--dataset` | Dataset to evaluate | `val` |
| `--output-dir` | Output directory for results | `.` |
| `--dtc-threshold` | Detection threshold | `0.5` |
| `--gtc-threshold` | Ground truth threshold | `0.5` |
| `--cttc-threshold` | Collar threshold (sec) | `0.2` |

### Examples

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

→ **[Evaluation Metrics](Evaluation-Metrics)** for metric details

---

## list-data-dir

List configured data directories.

### Syntax

```bash
g5 list-data-dir [OPTIONS]
```

### Options

| Option | Description | Options |
|--------|-------------|---------|
| `--type` | Directory type | `training`, `validation`, `evaluation`, `all` |

### Examples

```bash
# List all directories
g5 list-data-dir --type all

# List only training directories
g5 list-data-dir --type training

# List validation directories
g5 list-data-dir --type validation
```

---

## list-all-audio-files

List all audio files in configured data directories.

### Syntax

```bash
g5 list-all-audio-files
```

### Example

```bash
g5 list-all-audio-files
```

Outputs paths to all `.wav` files found in train/val/test directories.

---

## viz-segments

Visualize audio segments for specific classes.

### Syntax

```bash
g5 viz-segments [OPTIONS]
```

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `--split`, `-s` | Data split | `train` |
| `--max-segments` | Max segments to visualize | `5` |
| `--output-dir` | Output directory | `visualizations` |
| `--use-precomputed` | Use pre-computed feature arrays | `true` |

### Examples

```bash
# Visualize training segments
g5 viz-segments --split train

# Visualize validation segments
g5 viz-segments --split val --max-segments 10

# Specify output directory
g5 viz-segments --output-dir my_visualizations
```

→ **[Visualization](Visualization)** for details

---

## Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `CUDA_VISIBLE_DEVICES` | Select GPU device(s) | `0` or `0,1` |
| `HYDRA_FULL_ERROR` | Show full Hydra error traces | `1` |
| `MLFLOW_TRACKING_URI` | MLflow server URI | `http://localhost:5000` |

### Examples

```bash
# Use specific GPU
CUDA_VISIBLE_DEVICES=0 g5 train v1 --exp-name my_experiment

# Show full error traces
HYDRA_FULL_ERROR=1 g5 train v1 --exp-name my_experiment
```

---

## Complete Workflow Example

```bash
# 1. Check data directories
g5 list-data-dir --type all

# 2. Export features (run once)
g5 export-features --split all --type logmel@pcen

# 3. Verify features
g5 check-features --split all

# 4. Train model
g5 train v1 --exp-name experiment_1 \
    arch.training.learning_rate=0.001

# 5. Monitor training
mlflow ui --backend-store-uri outputs/mlflow_experiments/experiment_1/mlruns

# 6. Test best checkpoint
g5 test outputs/mlflow_experiments/experiment_1/checkpoints/last.ckpt

# 7. Visualize results
g5 viz-segments --split val --max-segments 10
```

---

## Troubleshooting

### Command not found

```bash
# Make sure you're in the virtual environment
source .venv/bin/activate

# Reinstall if needed
pip install -e .
```

### Out of memory

```bash
# Reduce episodes per epoch
g5 train v1 --exp-name my_experiment train_param.num_episodes=500

# Use V1 or V4 instead of V2/V3 (smaller models)
g5 train v1 --exp-name my_experiment
g5 train v4 --exp-name my_experiment
```

### Missing features

```bash
# Export features first
g5 export-features --split all
```

---

## Related Pages

- **[Configuration](Configuration)** - All configuration parameters
- **[Training Guide](Training-Guide)** - Detailed training instructions
- **[Workflow](Workflow)** - End-to-end pipeline guide
- **[Feature Extraction](Feature-Extraction)** - Feature extraction details

---

*The `g5` CLI provides a unified interface for all project operations, from feature extraction to model training and evaluation.*
