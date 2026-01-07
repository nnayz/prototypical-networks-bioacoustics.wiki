# DCASE Few-Shot Bioacoustic Classification

Welcome to the project documentation!

## What is this project?

This project classifies animal sounds (bioacoustics) using **few-shot learning**. The model can learn to recognize new species from just a few examples (5 shots per class).

## Quick Navigation

### 🚀 Getting Started
- [[Quick Start]] - Run your first experiment in 5 minutes
- [[CLI Guide]] - All available commands

### 🏗️ Architecture
- [[Architecture Comparison]] - V1 vs V2: Which one to use?
- [[V1 Architecture]] - Simple baseline model
- [[V2 Architecture]] - Enhanced deep learning model

### 📊 Results
- [[V1 Results]] - V1 performance and screenshots
- [[V2 Results]] - V2 performance and screenshots
- [[Metrics Guide]] - Understanding the evaluation metrics
- [Key Differences from DCASE2024](https://github.com/nnayz/uhh_project_dsai/wiki/Key-differences-from-DCASE-2024)

### 🔧 Technical Details
- [[Features Pipeline]] - How audio becomes features
- [[CLI Guide]] - Complete command reference
- [[Prototypical Network]] - Understanding Prototypical Networks

## Project Overview

**Goal**: Classify animal vocalizations (bat calls, bird songs, etc.) using only a few labeled examples.

**Approach**: Prototypical Networks - a few-shot learning method that learns to compare sounds.

**Two Versions**:
- **V1**: Simple, fast baseline (~2-3 hours training)
- **V2**: Enhanced model with attention (~4-5 hours training, better accuracy)

## Key Features

✅ **Two-phase pipeline**: Extract features once, train many times  
✅ **Feature caching**: Fast training with pre-computed features  
✅ **Two architectures**: Choose V1 or V2 based on your needs  
✅ **Comprehensive metrics**: Precision, Recall, F1, per-class accuracy  
✅ **MLflow tracking**: Visualize training progress  

## Quick Example

```bash
# 1. Extract features (one time)
g5 extract-features --exp-name my_experiment

# 2. Train V1 model
g5 train v1 --exp-name my_experiment

# 3. View results
mlflow ui --backend-store-uri outputs/mlflow_experiments/my_experiment/mlruns
```

## Links

- [Main README](../blob/main/README.md) - Project overview
- [Source Code](../tree/main) - Browse the code
- [Issues](../issues) - Report bugs or ask questions

---

**Need help?** Start with the [[Quick Start]] guide!
