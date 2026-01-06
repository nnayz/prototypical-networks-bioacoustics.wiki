# V1 Training Results

Complete results and analysis for the V1 (baseline) model.

## Training Configuration

- **Architecture**: Prototypical Network (V1)
- **Training Time**: ~2-3 hours
- **Epochs**: 50
- **Model Size**: ~2 MB
- **Parameters**: ~0.5M

## Performance Metrics

### Validation Results

| Metric | Value |
|--------|-------|
| **Accuracy** | XX% *(Add your actual result)* |
| **Precision** | XX% |
| **Recall** | XX% |
| **F1-Score** | XX% |
| **Average Per-Class Accuracy** | XX% |

### Test Results

| Metric | Value |
|--------|-------|
| **Accuracy** | XX% *(Add your actual result)* |
| **Precision** | XX% |
| **Recall** | XX% |
| **F1-Score** | XX% |

## Training Curves

### Loss Curves

**Training Loss:**
![V1 Training Loss](path/to/v1_training_loss.png)
*Add screenshot: Training loss decreasing over epochs*

**Validation Loss:**
![V1 Validation Loss](path/to/v1_val_loss.png)
*Add screenshot: Validation loss over epochs*

### Accuracy Curves

**Training Accuracy:**
![V1 Training Accuracy](path/to/v1_train_acc.png)
*Add screenshot: Training accuracy increasing over epochs*

**Validation Accuracy:**
![V1 Validation Accuracy](path/to/v1_val_acc.png)
*Add screenshot: Validation accuracy over epochs*

## MLflow Dashboard Screenshots

### Metrics Overview
![V1 MLflow Metrics](path/to/v1_mlflow_metrics.png)
*Add screenshot: MLflow dashboard showing all tracked metrics (loss, accuracy, precision, recall, F1)*

### Training vs Validation
![V1 Train Val Comparison](path/to/v1_train_val_comparison.png)
*Add screenshot: Side-by-side comparison of training and validation metrics*

## Confusion Matrix

![V1 Confusion Matrix](path/to/v1_confusion_matrix.png)
*Add screenshot: Confusion matrix showing per-class classification results*

**Analysis:**
- Best performing class: XX (XX% accuracy)
- Most confused classes: XX and XX
- Overall diagonal strength: XX%

## Per-Class Accuracy

![V1 Per-Class Accuracy](path/to/v1_per_class_acc.png)
*Add screenshot: Bar chart or table showing accuracy for each class*

| Class | Accuracy | Notes |
|-------|----------|-------|
| Class 1 | XX% | *(Add your results)* |
| Class 2 | XX% | |
| ... | ... | |

## Key Observations

### Training Stability
- ✅ Loss decreases smoothly
- ✅ No major spikes or instabilities
- ✅ Converges around epoch XX

### Overfitting Analysis
- Train accuracy: XX%
- Validation accuracy: XX%
- Gap: XX% *(Smaller is better)*

### Performance Highlights
- Best epoch: Epoch XX with XX% validation accuracy
- Final test accuracy: XX%
- Improvement over baseline: XX%

## Comparison with V2

| Metric | V1 | V2 | Difference |
|--------|-----|-----|------------|
| Val Accuracy | XX% | XX% | +X% |
| Test Accuracy | XX% | XX% | +X% |
| Training Time | 2-3h | 4-5h | +1-2h |

## Strengths

✅ Fast training (2-3 hours)  
✅ Stable convergence  
✅ Good baseline performance  
✅ Lightweight model (2 MB)  

## Areas for Improvement

⚠️ Lower accuracy compared to V2  
⚠️ Some classes show lower per-class accuracy  
⚠️ No attention mechanisms  
⚠️ Fixed distance metric limits flexibility  

## Recommendations

1. **For quick experiments**: V1 is perfect
2. **For best performance**: Consider V2
3. **For production**: Evaluate based on your accuracy requirements

## How to Add Screenshots

1. Take screenshots from MLflow UI during/after training
2. Save them in a `screenshots/v1/` folder in your repo
3. Update the image paths above to point to your screenshots
4. Or upload directly to the wiki using the GitHub wiki editor

## Next Steps

- Compare with [[V2 Results]] to see improvements
- Check [[Architecture Comparison]] for detailed differences
- Review [[Metrics Guide]] to understand the metrics

---

**Want to see better results?** Check out [[V2 Results]]!

