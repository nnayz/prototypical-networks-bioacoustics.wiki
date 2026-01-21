# DCASE Few-Shot Bioacoustic Event Detection

Welcome to the documentation for our few-shot bioacoustic event detection system! This project implements state-of-the-art prototypical networks for detecting and classifying animal vocalizations using only a handful of labeled examples.

## What is Few-Shot Bioacoustic Event Detection?

This project tackles the challenge of sound event detection in bioacoustics using **few-shot learning**. Given only 5 labeled examples of an animal vocalization, the system must detect and classify similar sounds throughout long field recordings.

### Key Features

- **🎯 Few-Shot Learning**: Learns from just 5 examples per species/call type
- **🦜 Bioacoustic Focus**: Specialized for animal vocalizations (mammals and birds)
- **🏗️ Multiple Architectures**: Four neural network architectures (V1, V2, V3, V4) with different trade-offs
- **⚡ Efficient Pipeline**: Pre-computed features for fast training
- **📊 Comprehensive Evaluation**: DCASE-compliant metrics (F1, Precision, Recall, PSDS)
- **🔧 Flexible Configuration**: Hydra-based configuration system

## Quick Start

```bash
# 1. Install dependencies
uv sync && source .venv/bin/activate

# 2. Export features (run once)
g5 export-features --split all --type logmel@pcen

# 3. Train a model
g5 train v1 --exp-name my_experiment

# 4. Test the model
g5 test outputs/mlflow_experiments/my_experiment/checkpoints/last.ckpt
```

→ **[Full Installation Guide](Installation)**

## How It Works

```
┌─────────────────────────────────────────────────────────────────┐
│                    TRAINING PIPELINE                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Phase 1 (Offline - Run Once):                                  │
│    .wav audio → STFT → Mel filterbank → Log/PCEN → .npy        │
│                                                                 │
│  Phase 2 (Online - Each Training Iteration):                    │
│    .npy features → DataModule → Episodes → ProtoNet → Loss     │
│                                                                 │
│  Inference (Testing):                                           │
│    5 labeled examples → Prototypes → Distance → Detection      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

The system uses **Prototypical Networks**, which learn an embedding space where classification is performed by computing distances to class prototypes (centroids).

→ **[Prototypical Networks Explained](Prototypical-Networks)**

## Documentation Structure

### 📚 Getting Started
- **[Installation](Installation)** - Setup and dependencies
- **[Dataset Info](Dataset-Info)** - Dataset structure and statistics
- **[Task Description](Task-Description)** - Problem definition and context

### 🧠 Core Concepts
- **[Prototypical Networks](Prototypical-Networks)** - Algorithm and mathematics
- **[Episodic Training](Episodic-Training)** - N-way K-shot training paradigm
- **[DCASE Baseline Comparison](DCASE-Baseline-Comparison)** - Differences from official baseline

### 💻 Implementation
- **[CLI Reference](CLI-Reference)** - All `g5` commands
- **[Configuration](Configuration)** - Hydra config system
- **[Project Structure](Project-Structure)** - Code organization
- **[Workflow](Workflow)** - End-to-end pipeline

### 🔧 Data Processing
- **[Feature Extraction](Feature-Extraction)** - Audio → logmel/PCEN
- **[Data Loading](Data-Loading)** - DataModule and datasets
- **[Annotation Format](Annotation-Format)** - CSV format and parsing

### 🏗️ Architectures
- **[Architecture Overview](Architecture-Overview)** - Comparison of V1, V2, V3, V4
- **[V1 Architecture](V1-Architecture)** - ResNet baseline
- **[V2 Architecture](V2-Architecture)** - ResNet + Attention
- **[V3 Architecture](V3-Architecture)** - Audio Spectrogram Transformer
- **[V4 Architecture](V4-Architecture)** - EfficientNet-B1 encoder

### 🎓 Training & Evaluation
- **[Training Guide](Training-Guide)** - How to train models
- **[Evaluation Metrics](Evaluation-Metrics)** - F1, Precision, Recall, PSDS
- **[Post-Processing](Post-Processing)** - Threshold optimization

### 📊 Results
- **[Performance Results](Results)** - Benchmark results
- **[Visualization](Visualization)** - Audio segment visualization

## Project Context

This project is based on **DCASE 2024 Task 5: Few-Shot Bioacoustic Event Detection**. We use a subset of the official challenge data for our experiments.

→ **[Official DCASE Challenge](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection)**

## Key Technologies

- **PyTorch & PyTorch Lightning** - Deep learning framework
- **Hydra** - Configuration management
- **Librosa** - Audio processing
- **MLflow** - Experiment tracking
- **Click** - Command-line interface

## Getting Help

If you're new to the project, we recommend following this path:

1. Start with **[Installation](Installation)** to set up your environment
2. Read **[Task Description](Task-Description)** to understand the problem
3. Follow the **[Workflow](Workflow)** guide for your first training run
4. Explore **[CLI Reference](CLI-Reference)** for available commands
5. Check **[Prototypical Networks](Prototypical-Networks)** to understand the algorithm

## Repository

**GitHub**: [nnayz/uhh_project_dsai](https://github.com/nnayz/uhh_project_dsai)

---

*Ready to get started? Head to **[Installation](Installation)** to set up your environment!*
