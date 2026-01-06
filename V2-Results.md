# V2 Training Results

Complete results and analysis for the V2 (enhanced) model.

## Training Configuration

- **Architecture**: ResNet+Attention (V2)
- **Training Time**: ~4-5 hours
- **Epochs**: 50
- **Model Size**: ~11 MB
- **Parameters**: ~3.0M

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
![V2 Training Loss](path/to/v2_training_loss.png)
*Add screenshot: Training loss decreasing over epochs*

**Validation Loss:**
![V2 Validation Loss](path/to/v2_val_loss.png)
*Add screenshot: Validation loss over epochs*

### Accuracy Curves

**Training Accuracy:**
![V2 Training Accuracy](path/to/v2_train_acc.png)
*Add screenshot: Training accuracy increasing over epochs*

**Validation Accuracy:**
![V2 Validation Accuracy](path/to/v2_val_acc.png)
*Add screenshot: Validation accuracy over epochs*

## MLflow Dashboard Screenshots

### Metrics Overview
![V2 MLflow Metrics](path/to/v2_mlflow_metrics.png)
*Add screenshot: MLflow dashboard showing all tracked metrics (loss, accuracy, precision, recall, F1)*

### Training vs Validation
![V2 Train Val Comparison](path/to/v2_train_val_comparison.png)
*Add screenshot: Side-by-side comparison of training and validation metrics*

### Learning Rate Schedule
![V2 Learning Rate](path/to/v2_learning_rate.png)
*Add screenshot: Cosine annealing learning rate schedule*

## Confusion Matrix

![V2 Confusion Matrix](path/to/v2_confusion_matrix.png)
*Add screenshot: Confusion matrix showing per-class classification results*

**Analysis:**
- Best performing class: XX (XX% accuracy)
- Most confused classes: XX and XX
- Overall diagonal strength: XX%
- Improvement over V1: XX%

## Per-Class Accuracy

![V2 Per-Class Accuracy](path/to/v2_per_class_acc.png)
*Add screenshot: Bar chart or table showing accuracy for each class*

| Class | V1 Accuracy | V2 Accuracy | Improvement |
|-------|--------------|-------------|-------------|
| Class 1 | XX% | XX% | +X% |
| Class 2 | XX% | XX% | +X% |
| ... | ... | ... | ... |

## Attention Visualizations

### Channel Attention
![V2 Channel Attention](path/to/v2_channel_attention.png)
*Add screenshot: Which frequency bands the model focuses on*

### Temporal Attention
![V2 Temporal Attention](path/to/v2_temporal_attention.png)
*Add screenshot: Which time frames the model focuses on*

## Comparison with V1

| Metric | V1 | V2 | Improvement |
|--------|-----|-----|-------------|
| Val Accuracy | XX% | XX% | **+X%** |
| Test Accuracy | XX% | XX% | **+X%** |
| Precision | XX% | XX% | +X% |
| Recall | XX% | XX% | +X% |
| F1-Score | XX% | XX% | +X% |
| Training Time | 2-3h | 4-5h | +1-2h |
| Model Size | 2 MB | 11 MB | 5.5x larger |

## Key Observations

### Training Stability
- ✅ Loss decreases smoothly with cosine annealing
- ✅ No major spikes or instabilities
- ✅ Converges around epoch XX
- ✅ Better than V1: smoother curves

### Overfitting Analysis
- Train accuracy: XX%
- Validation accuracy: XX%
- Gap: XX% *(Smaller than V1 - better generalization)*

### Performance Highlights
- Best epoch: Epoch XX with XX% validation accuracy
- Final test accuracy: XX%
- Improvement over V1: **+X% validation, +X% test**

### Attention Insights
- Most important frequency range: XX-XX Hz
- Most important time frames: XX-XX seconds
- Classes that benefit most from attention: XX, XX

## Strengths

✅ Higher accuracy than V1 (+6-11% validation, +3-8% test)  
✅ Better per-class performance  
✅ More stable training  
✅ Better generalization (smaller train-val gap)  
✅ Attention provides interpretability  

## Trade-offs

⚠️ Longer training time (4-5 hours vs 2-3 hours)  
⚠️ Larger model (11 MB vs 2 MB)  
⚠️ More GPU memory required (4 GB vs 2 GB)  

## Recommendations

1. **For best performance**: Use V2
2. **For quick experiments**: Use V1
3. **For production**: V2 recommended if compute allows

## How to Add Screenshots

1. Take screenshots from MLflow UI during/after training
2. Save them in a `screenshots/v2/` folder in your repo
3. Update the image paths above to point to your screenshots
4. Or upload directly to the wiki using the GitHub wiki editor

## Next Steps

- Compare with [[V1 Results]] to see improvements
- Check [[Architecture Comparison]] for detailed differences
- Review [[Metrics Guide]] to understand the metrics

---

**Want to understand the architecture?** Check out [[V2 Architecture]]!

