# Results

This page presents performance results for the trained models on the validation dataset (ME, PB, PB24).

## Experiment Naming Convention

Experiments follow this naming pattern: `{arch}-{features}-[neg-contrast]-[neg-csv]-[monitor]`

- **arch**: Architecture version (v1, v2)
- **features**: Feature type (logmel, pcen)
- **neg-contrast**: If present, negative contrast loss was used
- **neg-csv**: If present, NEG annotations from CSV files were used instead of gap-based negative extraction
- **monitor**: Model selection criterion
  - `-f`: Best model selected by validation F-measure
  - (no suffix): Best model selected by validation accuracy

**Training Note**: All experiments were run with two checkpoints saved during training.

## Validation Set Performance (DCASE Evaluation)

Performance on the validation subset (ME, PB, PB24) using DCASE-style segment-based evaluation at threshold 0.5.

### Summary Table

| Experiment | F1-Score | Precision | Recall | Best Epoch | Monitor |
|------------|----------|-----------|--------|------------|---------|
| **v1-pcen-neg-csv-f** | **47.64** | **52.04%** | 43.93% | 15 | F-measure |
| **v1-logmel-f** | 40.49 | 39.21% | 41.85% | 1 | F-measure |
| **v1-pcen-f** | 40.22 | 36.69% | 44.49% | 20 | F-measure |
| **v1-logmel-neg-contrast** | 34.53 | 31.19% | 38.68% | 11 | Accuracy |
| **v1-logmel-neg-contrast-f** | 34.62 | 26.89% | 48.55% | 7 | F-measure |
| **v1-pcen-neg-contrast-f** | 34.20 | 25.54% | 51.74% | 15 | F-measure |
| **v2-logmel-neg-contrast-f** | 2.05 | 1.06% | 35.82% | 18 | F-measure |

### Best Model: v1-pcen-neg-csv-f

The **v1-pcen-neg-csv-f** experiment achieved the best overall F1-score (47.64) at epoch 15, using PCEN features and CSV NEG annotations for negative sampling.

### Per-Folder Performance

#### v1-logmel-f (Best Model)

| Folder | F1-Score | Precision | Recall |
|--------|----------|-----------|--------|
| ME | 74.55% | 70.69% | 78.85% |
| PB | 32.02% | 29.35% | 35.22% |
| PB24 | 33.96% | 35.36% | 32.67% |

#### v1-pcen-f

| Folder | F1-Score | Precision | Recall |
|--------|----------|-----------|--------|
| ME | 54.86% | 39.02% | 92.31% |
| PB | 36.23% | 30.63% | 44.35% |
| PB24 | 34.77% | 42.58% | 29.37% |

#### v1-logmel-neg-contrast

| Folder | F1-Score | Precision | Recall |
|--------|----------|-----------|--------|
| ME | 56.67% | 39.84% | 98.08% |
| PB | 27.27% | 22.81% | 33.91% |
| PB24 | 30.71% | 36.70% | 26.40% |

#### v1-logmel-neg-contrast-f

| Folder | F1-Score | Precision | Recall |
|--------|----------|-----------|--------|
| ME | 54.05% | 37.59% | 96.15% |
| PB | 32.65% | 28.48% | 38.26% |
| PB24 | 26.64% | 20.07% | 39.60% |

#### v1-pcen-neg-contrast-f

| Folder | F1-Score | Precision | Recall |
|--------|----------|-----------|--------|
| ME | 29.70% | 17.63% | 94.23% |
| PB | 34.83% | 28.15% | 45.65% |
| PB24 | 39.47% | 39.67% | 39.27% |

#### v2-logmel-neg-contrast-f

| Folder | F1-Score | Precision | Recall |
|--------|----------|-----------|--------|
| ME | 12.83% | 7.11% | 65.38% |
| PB | 0.98% | 0.50% | 31.30% |
| PB24 | 2.78% | 1.46% | 27.39% |

## Episodic Training Metrics

These metrics are from the episodic validation during training (different from DCASE evaluation).

| Experiment | Best Val F-measure | Best Val Acc | Final Val Acc | Final Train Acc |
|------------|-------------------|--------------|---------------|-----------------|
| v1-logmel-f | 46.49 | 93.15% | 93.15% | 98.19% |
| v1-logmel-neg-contrast | 39.75 | 74.90% | 72.88% | 98.04% |
| v1-logmel-neg-contrast-f | 47.53 | 71.11% | 71.11% | 97.23% |
| v1-pcen-f | 52.28 | 49.24% | 49.24% | 99.04% |
| v1-pcen-neg-contrast-f | 47.67 | 45.27% | 45.27% | 97.30% |
| v2-logmel-neg-contrast-f | 14.31 | 31.73% | 31.73% | 89.56% |

## Feature Comparison

### Logmel vs PCEN (V1 Architecture)

| Feature Type | F1-Score | Precision | Recall | Notes |
|-------------|----------|-----------|--------|-------|
| **Logmel** (v1-logmel-f) | 40.49 | 39.21% | 41.85% | Best overall F1 |
| **PCEN** (v1-pcen-f) | 40.22 | 36.69% | 44.49% | Comparable F1, higher recall |

Both feature types achieve similar F1-scores with Logmel having slightly higher precision and PCEN having higher recall.

### Impact of Negative Contrast Loss

| Configuration | F1-Score | Precision | Recall | Notes |
|--------------|----------|-----------|--------|-------|
| v1-logmel-f (no neg contrast) | 40.49 | 39.21% | 41.85% | Best |
| v1-logmel-neg-contrast-f (with neg contrast) | 34.62 | 26.89% | 48.55% | -5.87 F1 |
| v1-pcen-f (no neg contrast) | 40.22 | 36.69% | 44.49% | Best PCEN |
| v1-pcen-neg-contrast-f (with neg contrast) | 34.20 | 25.54% | 51.74% | -6.02 F1 |

**Finding**: Adding negative contrast loss increases recall but significantly decreases precision, leading to a net decrease in F1-score.

### Impact of CSV NEG Annotations

| Configuration | F1-Score | Precision | Recall | Notes |
|--------------|----------|-----------|--------|-------|
| v1-pcen-f (gap-based negatives) | 40.22 | 36.69% | 44.49% | Baseline |
| **v1-pcen-neg-csv-f (CSV NEG annotations)** | **47.64** | **52.04%** | 43.93% | **+7.42 F1** |

**Finding**: Using explicit NEG annotations from CSV files instead of gap-based negative extraction significantly improves performance:
- **+7.42 F1** improvement over gap-based negatives
- **+15.35% precision** improvement (36.69% → 52.04%)
- Recall remains comparable (44.49% → 43.93%)

The CSV NEG annotations provide cleaner, more reliable negative samples compared to automatically extracted gaps between positive events.

## Architecture Comparison

| Architecture | Best F1 | Experiment | Notes |
|-------------|---------|------------|-------|
| **V1** | 40.49 | v1-logmel-f | Best performing |
| **V2** | 2.05 | v2-logmel-neg-contrast-f | Very poor performance |

**Finding**: V2 architecture shows significant training difficulties on this task and fails to achieve reasonable performance.

## Convergence Speed

| Experiment | Epochs to Best | Best Val F-measure | Final Epoch |
|------------|---------------|-------------------|-------------|
| v1-logmel-f | 1 | 46.49 | 12 |
| v1-logmel-neg-contrast | 11 | - (acc monitor) | 22 |
| v1-logmel-neg-contrast-f | 7 | 47.53 | 18 |
| v1-pcen-f | 20 | 52.28 | 31 |
| v1-pcen-neg-contrast-f | 15 | 47.67 | 26 |
| v2-logmel-neg-contrast-f | 18 | 14.31 | 29 |

**Finding**: v1-logmel-f converges very quickly (best at epoch 1), while PCEN models require more epochs to converge.

## Key Findings

1. **Best Configuration**: V1 + PCEN + CSV NEG Annotations
   - Best F1-Score: **47.64** (v1-pcen-neg-csv-f)
   - +7.42 F1 improvement over gap-based negatives
   - Highest precision (52.04%) among all experiments

2. **CSV NEG Annotations**: Major performance boost
   - Using explicit NEG annotations instead of gap-based extraction is highly beneficial
   - Provides cleaner negative samples for training
   - Significantly improves precision without sacrificing recall

3. **Feature Type**: PCEN outperforms Logmel (with CSV NEG)
   - PCEN + CSV NEG: 47.64 F1 (best)
   - Logmel: 40.49 F1
   - PCEN benefits more from quality negative samples

4. **Negative Contrast Loss**: Hurts performance
   - Reduces F1 by ~6 points
   - Increases recall but severely hurts precision
   - Not recommended for this task

5. **V2 Architecture**: Fails to converge properly
   - Achieves only 2.05 F1
   - May need hyperparameter tuning or architecture adjustments

6. **Training Insights**:
   - v1-pcen-neg-csv-f: Best model at epoch 15
   - PCEN models need more epochs to converge (15-20 epochs)
   - All V1 models show high training accuracy (~97-99%)

7. **Per-Folder Observations**:
   - ME folder shows highest F1 across all models
   - PB and PB24 folders are more challenging
   - Models with negative contrast show very high recall on ME (>90%) but poor precision

## Reproducing Results

### V1 Best Configuration (PCEN + CSV NEG)

```bash
g5 train v1 --exp-name v1-pcen-neg-csv-f \
    features.feature_types=pcen \
    train_param.use_csv_neg_annotations=true \
    checkpoint.monitor=val/fmeasure \
    checkpoint.mode=max
```

### V1 Logmel Configuration

```bash
g5 train v1 --exp-name v1-logmel-f \
    features.feature_types=logmel \
    checkpoint.monitor=val/fmeasure \
    checkpoint.mode=max
```

### V1 PCEN Configuration (Gap-based Negatives)

```bash
g5 train v1 --exp-name v1-pcen-f \
    features.feature_types=pcen \
    arch.training.monitor=val/fmeasure
```

### V1 with Negative Contrast

```bash
g5 train v1 --exp-name v1-logmel-neg-contrast-f \
    features.feature_types=logmel \
    arch.training.negative_contrast=true \
    arch.training.monitor=val/fmeasure
```

## MLflow Experiment Tracking

All experiments are tracked in MLflow:

```bash
# View experiment results
mlflow ui --backend-store-uri outputs/mlflow_experiments/

# Navigate to http://localhost:5000
```

**Tracked Metrics**:
- train/loss, train/acc
- val/loss, val/acc, val/fmeasure
- Learning rate (lr)
- Per-epoch checkpoints and evaluations

## Related Pages

- **[Architecture Overview](Architecture-Overview)** - Model architectures
- **[Training Guide](Training-Guide)** - How to train
- **[Evaluation Metrics](Evaluation-Metrics)** - Metric definitions
- **[Post-Processing](Post-Processing)** - Improving predictions
- **[Visualization](Visualization)** - Visualizing results

---

*Results last updated: January 2026. Best model: v1-pcen-neg-csv-f (F1: 47.64). Experiments tracked in `outputs/mlflow_experiments/`.*
