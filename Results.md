# Results

This page presents performance results for the three architectures (V1, V2, V3) on the validation and evaluation datasets.

**Note**: This page contains placeholder sections. Actual results to be added after training experiments.

## Validation Set Performance

Performance on the validation subset (ME, PB, PB24):

### Summary Table

| Architecture | F1-Score | Precision | Recall | Parameters | Training Time |
|-------------|----------|-----------|--------|------------|---------------|
| **V1 (ResNet Baseline)** | TBD | TBD | TBD | ~0.5M | ~3-4h |
| **V2 (ResNet + Attention)** | TBD | TBD | TBD | ~3M | ~4-5h |
| **V3 (Transformer)** | TBD | TBD | TBD | ~5M | ~5-6h |

*TBD = To Be Determined (results to be added after training)*

### Per-Folder Performance

#### ME (Folder 1)

| Architecture | F1 | Precision | Recall | Notes |
|-------------|-----|-----------|--------|-------|
| V1 | TBD | TBD | TBD | - |
| V2 | TBD | TBD | TBD | - |
| V3 | TBD | TBD | TBD | - |

#### PB (Folder 2)

| Architecture | F1 | Precision | Recall | Notes |
|-------------|-----|-----------|--------|-------|
| V1 | TBD | TBD | TBD | - |
| V2 | TBD | TBD | TBD | - |
| V3 | TBD | TBD | TBD | - |

#### PB24 (Folder 3)

| Architecture | F1 | Precision | Recall | Notes |
|-------------|-----|-----------|--------|-------|
| V1 | TBD | TBD | TBD | - |
| V2 | TBD | TBD | TBD | - |
| V3 | TBD | TBD | TBD | - |

## Evaluation Set Performance

Performance on the evaluation subset (HB, PW, RD):

### Summary Table

| Architecture | F1-Score | Precision | Recall | Notes |
|-------------|----------|-----------|--------|-------|
| **V1** | TBD | TBD | TBD | - |
| **V2** | TBD | TBD | TBD | - |
| **V3** | TBD | TBD | TBD | - |

### Per-Folder Performance

#### HB (Folder 1)

| Architecture | F1 | Precision | Recall | Notes |
|-------------|-----|-----------|--------|-------|
| V1 | TBD | TBD | TBD | - |
| V2 | TBD | TBD | TBD | - |
| V3 | TBD | TBD | TBD | - |

#### PW (Folder 2)

| Architecture | F1 | Precision | Recall | Notes |
|-------------|-----|-----------|--------|-------|
| V1 | TBD | TBD | TBD | - |
| V2 | TBD | TBD | TBD | - |
| V3 | TBD | TBD | TBD | - |

#### RD (Folder 3)

| Architecture | F1 | Precision | Recall | Notes |
|-------------|-----|-----------|--------|-------|
| V1 | TBD | TBD | TBD | - |
| V2 | TBD | TBD | TBD | - |
| V3 | TBD | TBD | TBD | - |

## Training Curves

### V1 Training

**Placeholder for V1 training curves:**
- Loss vs Epoch
- Accuracy vs Epoch
- Learning rate schedule

*Curves to be added after training*

### V2 Training

**Placeholder for V2 training curves:**
- Loss vs Epoch (with augmentation impact)
- Accuracy vs Epoch
- Attention weight evolution

*Curves to be added after training*

### V3 Training

**Placeholder for V3 training curves:**
- Loss vs Epoch (with warmup)
- Accuracy vs Epoch
- Attention map visualization

*Curves to be added after training*

## Feature Comparison

### Logmel vs PCEN

| Feature Type | V1 F1 | V2 F1 | V3 F1 | Notes |
|-------------|-------|-------|-------|-------|
| **Logmel** | TBD | TBD | TBD | - |
| **PCEN** | TBD | TBD | TBD | - |

*Results to be added after feature ablation study*

## Hyperparameter Sensitivity

### Learning Rate

| LR | V1 F1 | V2 F1 | V3 F1 |
|----|-------|-------|-------|
| 0.0005 | TBD | TBD | TBD |
| 0.001 | TBD | TBD | TBD |
| 0.002 | TBD | TBD | TBD |

### Episode Configuration

| k_way | n_shot | V1 F1 | V2 F1 | V3 F1 |
|-------|--------|-------|-------|-------|
| 5 | 5 | TBD | TBD | TBD |
| 10 | 5 | TBD | TBD | TBD |
| 15 | 5 | TBD | TBD | TBD |

## Post-Processing Impact

### V1 Post-Processing

| Method | F1 (Raw) | F1 (Post-Processed) | Improvement |
|--------|----------|---------------------|-------------|
| Baseline | TBD | TBD | TBD |
| Duration Filter | TBD | TBD | TBD |
| Event Merging | TBD | TBD | TBD |
| Combined | TBD | TBD | TBD |

### V2 Post-Processing

| Method | F1 (Raw) | F1 (Post-Processed) | Improvement |
|--------|----------|---------------------|-------------|
| Baseline | TBD | TBD | TBD |
| Combined | TBD | TBD | TBD |

## Ablation Studies

### V2 Attention Ablation

| Configuration | F1 | Notes |
|--------------|-----|-------|
| Full (Channel + Temporal) | TBD | - |
| Channel Only | TBD | - |
| Temporal Only | TBD | - |
| No Attention | TBD | - |

### V2 Augmentation Ablation

| Augmentation | F1 | Notes |
|-------------|-----|-------|
| Full (SpecAug + Noise) | TBD | - |
| SpecAugment Only | TBD | - |
| Noise Only | TBD | - |
| No Augmentation | TBD | - |

### V3 Pooling Ablation

| Pooling Strategy | F1 | Notes |
|-----------------|-----|-------|
| CLS Token | TBD | - |
| Mean Pooling | TBD | - |

## Model Size vs Performance

| Architecture | Parameters | FLOPs | Memory (GB) | F1-Score | Training Time |
|-------------|-----------|-------|-------------|----------|---------------|
| V1 | 0.5M | 240M | 2 | TBD | ~3-4h |
| V2 | 3M | 300M | 4 | TBD | ~4-5h |
| V3 | 5M | 1.1B | 6 | TBD | ~5-6h |

## Convergence Speed

### Epochs to Best Validation Accuracy

| Architecture | Epochs to Best | Best Val Acc | Final Val Acc |
|-------------|---------------|-------------|---------------|
| V1 | TBD | TBD | TBD |
| V2 | TBD | TBD | TBD |
| V3 | TBD | TBD | TBD |

## Error Analysis

### Common Failure Cases

**Placeholder for error analysis:**

1. **False Positives**
   - Background noise misclassified as calls
   - Examples: [TBD]

2. **False Negatives**
   - Missed faint vocalizations
   - Examples: [TBD]

3. **Boundary Errors**
   - Onset/offset time mismatches
   - Examples: [TBD]

*Detailed analysis to be added after evaluation*

## Comparison with DCASE Baseline

### Our Implementation vs Official Baseline

| Metric | DCASE Baseline | Our V1 | Our V2 | Our V3 |
|--------|---------------|--------|--------|--------|
| F1 (Val) | ~0.50-0.55 | TBD | TBD | TBD |
| Parameters | ~0.1M | 0.5M | 3M | 5M |
| Training Time | ~2-3h | ~3-4h | ~4-5h | ~5-6h |

**Note**: Direct comparison is difficult due to different validation sets (we use ME, PB, PB24 subset).

## Key Findings

**Placeholder for key findings:**

1. **Best Architecture**: [TBD after experiments]
   - F1-Score: [TBD]
   - Trade-offs: [TBD]

2. **Feature Type**: [TBD]
   - Logmel vs PCEN: [TBD]

3. **Post-Processing Impact**: [TBD]
   - F1 improvement: [TBD]

4. **Training Insights**: [TBD]
   - Convergence: [TBD]
   - Overfitting: [TBD]

*Findings to be documented after completing all experiments*

## Reproducing Results

### V1 Best Configuration

```bash
# To be filled in with best hyperparameters
g5 train v1 --exp-name v1_best \
    arch.training.learning_rate=TBD \
    train_param.k_way=TBD \
    features.feature_types=TBD
```

### V2 Best Configuration

```bash
# To be filled in with best hyperparameters
g5 train v2 --exp-name v2_best \
    arch.training.learning_rate=TBD \
    arch.augmentation.enabled=true
```

### V3 Best Configuration

```bash
# To be filled in with best hyperparameters
g5 train v3 --exp-name v3_best \
    arch.training.learning_rate=TBD \
    arch.training.warmup_epochs=TBD
```

## MLflow Experiment Tracking

All experiments are tracked in MLflow:

```bash
# View experiment results
mlflow ui --backend-store-uri outputs/mlflow_experiments/

# Navigate to http://localhost:5000
```

**Tracked Metrics**:
- train_loss, train_acc
- val_loss, val_acc
- test_f1, test_precision, test_recall
- Learning rate
- Epoch time

## Related Pages

- **[Architecture Overview](Architecture-Overview)** - Model architectures
- **[Training Guide](Training-Guide)** - How to train
- **[Evaluation Metrics](Evaluation-Metrics)** - Metric definitions
- **[Post-Processing](Post-Processing)** - Improving predictions
- **[Visualization](Visualization)** - Visualizing results

---

*This page will be updated with actual results after completing training and evaluation experiments. Placeholder sections marked with "TBD" indicate where data should be added.*
