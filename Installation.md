# Installation Guide

This guide will help you set up the DCASE Few-Shot Bioacoustic Event Detection project on your system.

## Requirements

### System Requirements
- **Operating System**: Linux, macOS, or Windows (with WSL recommended)
- **Python**: 3.12 or higher
- **GPU**: NVIDIA GPU with CUDA support (recommended for training)
- **Disk Space**: ~10GB for datasets + features
- **RAM**: 16GB minimum, 32GB recommended

### Software Requirements
- **uv** - Fast Python package manager (recommended)
- **Git** - Version control
- **CUDA** (optional) - For GPU acceleration

## Installation Steps

### 1. Clone the Repository

```bash
git clone git@github.com:nnayz/uhh_project_dsai.git
cd uhh_project_dsai
```

### 2. Install Dependencies Using UV (Recommended)

[UV](https://github.com/astral-sh/uv) is a fast Python package manager that simplifies dependency management.

#### Install UV

```bash
# On macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# On Windows (PowerShell)
irm https://astral.sh/uv/install.ps1 | iex
```

#### Install Project Dependencies

```bash
# Sync all dependencies from pyproject.toml
uv sync

# Activate the virtual environment
source .venv/bin/activate  # On Linux/Mac
# or
.venv\Scripts\activate  # On Windows
```

### 3. Alternative: Install Using Pip

If you prefer pip:

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
source .venv/bin/activate  # On Linux/Mac
# or
.venv\Scripts\activate  # On Windows

# Install dependencies
pip install -e .
```

### 4. Verify Installation

```bash
# Check that the CLI is installed
g5 --help

# Expected output:
# Usage: g5 [OPTIONS] COMMAND [ARGS]...
#
# Commands:
#   train           Train model
#   test            Test model
#   export-features Export features
#   ...
```

## Setting Up Data

### Data Directory Structure

The project expects data in the following structure:

```
/data/msc-proj/
├── Training_Set/
│   ├── BV/
│   ├── HT/
│   ├── JD/
│   ├── MT/
│   └── WMW/
├── Validation_Set_DSAI_2025_2026/
│   ├── ME/
│   ├── PB/
│   └── PB24/
└── Evaluation_Set_DSAI_2025_2026/
    ├── HB/
    ├── PW/
    └── RD/
```

### Configure Data Paths

If your data is in a different location, edit `conf/config.yaml`:

```yaml
path:
  root_dir: /your/data/path
  train_dir: /your/data/path/Training_Set
  eval_dir: /your/data/path/Validation_Set_DSAI_2025_2026
  test_dir: /your/data/path/Evaluation_Set_DSAI_2025_2026
```

### Verify Data Setup

```bash
# List data directories
g5 list-data-dir --type all

# List all audio files
g5 list-all-audio-files
```

→ **[Dataset Info](Dataset-Info)** for detailed dataset information

## GPU Setup (Optional but Recommended)

### Check CUDA Installation

```bash
# Check if CUDA is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA version: {torch.version.cuda}')"
```

### Install CUDA-Specific PyTorch (if needed)

```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Specify GPU Device

```bash
# Use specific GPU
CUDA_VISIBLE_DEVICES=0 g5 train v1 --exp-name my_experiment

# Use multiple GPUs
CUDA_VISIBLE_DEVICES=0,1 g5 train v1 --exp-name my_experiment
```

## Dependencies Overview

### Core Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| **torch** | 2.9+ | Deep learning framework |
| **pytorch-lightning** | 2.6+ | Training orchestration |
| **hydra-core** | 1.3+ | Configuration management |
| **librosa** | 0.11+ | Audio processing |
| **click** | 8.3+ | CLI framework |

### Data Processing

| Package | Version | Purpose |
|---------|---------|---------|
| **numpy** | 2.3+ | Numerical computing |
| **scipy** | 1.14+ | Scientific computing |
| **pandas** | 2.2+ | Data manipulation |
| **scikit-learn** | 1.6+ | Machine learning utilities |

### Evaluation

| Package | Version | Purpose |
|---------|---------|---------|
| **mir_eval** | - | Audio event detection metrics |
| **psds_eval** | - | Polyphonic Sound Detection Score |
| **sed_scores_eval** | - | Sound event detection evaluation |

### Visualization & Logging

| Package | Version | Purpose |
|---------|---------|---------|
| **matplotlib** | 3.10+ | Plotting |
| **seaborn** | 0.13+ | Statistical visualization |
| **mlflow** | 2.19+ | Experiment tracking |

## Troubleshooting

### Issue: `g5` command not found

**Solution**:
```bash
# Make sure virtual environment is activated
source .venv/bin/activate

# Reinstall the package
pip install -e .
```

### Issue: CUDA out of memory

**Solutions**:
```bash
# Reduce batch size via episodes
g5 train v1 --exp-name my_experiment train_param.num_episodes=500

# Use smaller architecture
g5 train v1 --exp-name my_experiment  # V1 uses less memory than V2/V3
```

### Issue: Import errors

**Solution**:
```bash
# Reinstall all dependencies
uv sync --force

# Or with pip
pip install -e . --force-reinstall
```

### Issue: Librosa audio loading errors

**Solution**:
```bash
# Install audio backend
# On Ubuntu/Debian
sudo apt-get install libsndfile1 ffmpeg

# On macOS
brew install libsndfile ffmpeg

# On Windows
# Install from https://ffmpeg.org/download.html
```

### Issue: Data path not found

**Solution**:
```bash
# Check your data path configuration
cat conf/config.yaml | grep -A 5 "path:"

# Update paths if needed
vim conf/config.yaml
```

## Next Steps

Now that you have installed the project, you can:

1. **[Export Features](Feature-Extraction)** - Pre-compute audio features
   ```bash
   g5 export-features --split all --type logmel@pcen
   ```

2. **[Train a Model](Training-Guide)** - Start your first training run
   ```bash
   g5 train v1 --exp-name my_first_experiment
   ```

3. **[Explore the Dataset](Dataset-Info)** - Learn about the data

4. **[Understand the Pipeline](Workflow)** - See the end-to-end workflow

## Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `CUDA_VISIBLE_DEVICES` | Select GPU device(s) | `0` or `0,1` |
| `HYDRA_FULL_ERROR` | Show full Hydra error traces | `1` |
| `MLFLOW_TRACKING_URI` | MLflow tracking server | `http://localhost:5000` |

## Updating the Project

```bash
# Pull latest changes
git pull origin main

# Update dependencies
uv sync

# Or with pip
pip install -e . --upgrade
```

---

**Need help?** Check the [CLI Reference](CLI-Reference) for available commands or the [Workflow](Workflow) guide for step-by-step instructions.
