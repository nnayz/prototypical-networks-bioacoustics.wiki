# DCASE Baseline Comparison

This page explains the key differences between our implementation and the official DCASE 2024 Task 5 baseline.

## Overview

Our implementation is based on DCASE 2024 Task 5 but includes several modifications for educational purposes and to explore different architectural approaches.

→ **[Official DCASE Baseline](https://github.com/c4dm/dcase-few-shot-bioacoustic)**

## Dataset Differences

### Our Implementation Uses a Subset

| Split | Official DCASE | Our Implementation | Reason |
|-------|---------------|-------------------|--------|
| **Training** | 5 folders (174 files) | ✅ Same (5 folders, 174 files) | Full training data |
| **Validation** | 6 folders (43 files) | 🔸 3 folders (12 files): ME, PB, PB24 | Faster experimentation |
| **Evaluation** | 8 folders (66 files) | 🔸 3 folders (31 files): HB, PW, RD | Manageable eval set |

**Impact**: Our validation/evaluation results are not directly comparable to official DCASE leaderboard results.

## Architecture Differences

### Model Architectures

| Aspect | DCASE Baseline | Our Implementation |
|--------|---------------|-------------------|
| **Encoder** | Simple Conv4 | V1: ResNet baseline<br>V2: ResNet + Attention<br>V3: Audio Transformer |
| **Embedding Dim** | 128 | V1: 2048<br>V2: 1024<br>V3: Variable |
| **Distance Metric** | Cosine | V1: Euclidean<br>V2: Learnable MLP<br>V3: Euclidean |
| **Pooling** | Global Average | V1: Adaptive Average<br>V2: Dual (GAP + GMP)<br>V3: CLS token or Mean |
| **Augmentation** | None | V1: None<br>V2: SpecAugment + Noise<br>V3: None |

### V1 vs DCASE Baseline

**Similarities**:
- Both use convolutional encoders
- Both use prototypical networks
- Both trained episodically

**Differences**:
- **Embedding size**: 2048 (ours) vs 128 (DCASE)
- **Distance**: Euclidean (ours) vs Cosine (DCASE)
- **Architecture**: ResNet-style (ours) vs Simple Conv4 (DCASE)

## Preprocessing Differences

### Feature Extraction

| Aspect | DCASE Baseline | Our Implementation |
|--------|---------------|-------------------|
| **Feature Types** | PCEN only | Logmel + PCEN (both supported) |
| **Sample Rate** | 22050 Hz | ✅ Same (22050 Hz) |
| **N-Mels** | 128 | ✅ Same (128) |
| **N-FFT** | 1024 | ✅ Same (1024) |
| **Hop Length** | 512 | 🔸 256 (higher time resolution) |
| **Storage** | On-the-fly | Pre-computed .npy files |

**Key Difference - Hop Length**:
- DCASE: 512 samples → ~23ms time resolution
- Ours: 256 samples → ~12ms time resolution (2x higher)
- **Impact**: Better temporal localization of events

### PCEN Parameters

Both implementations use similar PCEN parameters for robustness to background noise.

## Training Procedure Differences

### Episode Configuration

| Parameter | DCASE Baseline | Our Implementation |
|-----------|---------------|-------------------|
| **N-way** | 5 | 🔸 10 (more challenging) |
| **K-shot** | 5 | ✅ Same (5) |
| **N-query** | 5 | ✅ Same (5) |
| **Episodes/epoch** | Variable | 2000 |

**Impact**: Our 10-way episodes are more challenging (classifying among 10 classes vs 5).

### Training Configuration

| Aspect | DCASE Baseline | Our V1 | Our V2 |
|--------|---------------|--------|--------|
| **Optimizer** | Adam | AdamW | AdamW |
| **Learning Rate** | 0.001 | ✅ 0.001 | ✅ 0.001 |
| **LR Scheduler** | Step | StepLR (γ=0.65) | CosineAnnealing |
| **Max Epochs** | 100-200 | 200 | 50 |
| **Weight Decay** | 0 | 1e-4 | 1e-4 |
| **Gradient Clipping** | None | None | ✅ 1.0 |

### Negative Sampling

Both implementations use negative sampling during training, but with different strategies:

- **DCASE**: Samples negatives from unlabeled regions
- **Ours**: Configurable negative contrast sampling

## Evaluation Differences

### Metrics

| Metric | DCASE Baseline | Our Implementation |
|--------|---------------|-------------------|
| **F1-Score** | ✅ Primary metric | ✅ Primary metric |
| **Precision** | ✅ Reported | ✅ Reported |
| **Recall** | ✅ Reported | ✅ Reported |
| **PSDS** | ✅ Computed | 🔸 Supported but optional |
| **Per-class metrics** | Basic | ✅ Detailed (confusion matrix, per-class accuracy) |

### Post-Processing

| Aspect | DCASE Baseline | Our Implementation |
|--------|---------------|-------------------|
| **Thresholding** | Fixed or optimized | Adaptive optimization |
| **Median filtering** | Yes | Yes |
| **Event merging** | Collar-based | Collar-based |

## Code Structure Differences

### Framework

| Aspect | DCASE Baseline | Our Implementation |
|--------|---------------|-------------------|
| **Training Framework** | Custom loops | PyTorch Lightning |
| **Configuration** | YAML + argparse | Hydra |
| **CLI** | Python scripts | Click-based `g5` command |
| **Logging** | TensorBoard | MLflow (+ TensorBoard) |

**Benefits of Our Approach**:
- ✅ Better experiment tracking (MLflow)
- ✅ Easier configuration management (Hydra)
- ✅ More modular code (Lightning)
- ✅ Unified CLI interface

### Project Organization

```
DCASE Baseline:
├── train.py
├── eval.py
├── model.py
└── utils/

Our Implementation:
├── main.py              # Unified CLI
├── archs/               # Multiple architectures
│   ├── v1/
│   ├── v2/
│   └── v3/
├── preprocessing/       # DataModule + datasets
├── utils/               # Loss, metrics, evaluation
└── conf/                # Hydra configs
```

## Performance Comparison

### Expected Performance

Based on the differences, we expect:

| Metric | DCASE Baseline | Our V1 | Our V2 |
|--------|---------------|--------|--------|
| **Validation F1** | ~50-55% | ~45-50% | ~40-45% (with subset) |
| **Parameters** | ~0.1M | ~0.5M | ~3M |
| **Training Time** | ~2-3 hours | ~3-4 hours | ~4-5 hours |

**Note**: Direct comparison is difficult due to different validation sets.

## Design Decisions

### Why We Made These Changes

1. **Multiple Architectures (V1, V2, V3)**
   - Educational: Explore different approaches
   - Research: Compare ResNet, Attention, Transformers

2. **Higher Embedding Dimension**
   - Better representation capacity
   - Improved few-shot learning (in theory)
   - Trade-off: More parameters

3. **Pre-computed Features**
   - Faster training iterations
   - Consistent preprocessing
   - Trade-off: More disk space

4. **10-way Episodes**
   - More challenging training
   - Better generalization (in theory)
   - Matches realistic deployment scenarios

5. **PyTorch Lightning + Hydra**
   - Modern ML engineering practices
   - Better experiment management
   - Easier to extend and maintain

6. **Dataset Subset**
   - Faster experimentation cycles
   - Manageable for course project
   - Still maintains few-shot challenge

## When to Use Which

### Use DCASE Baseline If:
- ✅ You want official leaderboard results
- ✅ You need the simplest working implementation
- ✅ You have limited compute resources
- ✅ You want to reproduce published results

### Use Our Implementation If:
- ✅ You want to explore different architectures
- ✅ You need modern ML engineering tools
- ✅ You want detailed experiment tracking
- ✅ You're learning about few-shot learning
- ✅ You want to extend the codebase

## Reproducing DCASE Results

To more closely match DCASE baseline:

```bash
# Use V1 with cosine distance and smaller embedding
g5 train v1 --exp-name dcase_like \
    arch.model.embedding_dim=128 \
    arch.model.distance=cosine \
    train_param.k_way=5 \
    features.hop_mel=512
```

**Note**: Still won't be identical due to architectural differences.

## References

1. **DCASE 2024 Task 5**: [Official Baseline Repository](https://github.com/c4dm/dcase-few-shot-bioacoustic)

2. **Baseline Paper**: Nolasco, I., et al. (2024). "DCASE 2024 Task 5: Few-Shot Bioacoustic Event Detection"

3. **Our Implementation**: Focus on architectural exploration and modern ML engineering practices

## Related Pages

- **[Task Description](Task-Description)** - Problem definition
- **[V1 Architecture](V1-Architecture)** - Our baseline architecture
- **[Configuration](Configuration)** - How to modify parameters
- **[Dataset Info](Dataset-Info)** - Dataset subset details

---

*Our implementation builds on the DCASE baseline while exploring different architectures and using modern ML engineering tools. The core few-shot learning challenge remains the same.*
