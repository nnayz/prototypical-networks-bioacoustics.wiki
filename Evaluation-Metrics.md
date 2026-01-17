# Evaluation Metrics

This page explains the metrics used to evaluate few-shot bioacoustic event detection performance.

## Primary Metric: F1-Score

The F1-score is the primary evaluation metric for DCASE 2024 Task 5 and our implementation.

### Definition

F1-score is the harmonic mean of precision and recall:

$$
F1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}
$$

Where:
- **TP** (True Positives): Detected events that match ground truth
- **FP** (False Positives): Detected events that don't match ground truth
- **FN** (False Negatives): Ground truth events that weren't detected

### Event Matching

Two events match if they have sufficient Intersection-over-Union (IoU):

$$
\text{IoU}(a, b) = \frac{\text{Intersection}(a, b)}{\text{Union}(a, b)} = \frac{\min(a_{\text{end}}, b_{\text{end}}) - \max(a_{\text{start}}, b_{\text{start}})}{\max(a_{\text{end}}, b_{\text{end}}) - \min(a_{\text{start}}, b_{\text{start}})}
$$

**Default Threshold**: IoU ≥ 0.0 (any overlap)

### Example Calculation

```
Ground Truth Events:
  Event 1: [10.0s, 10.5s]
  Event 2: [15.0s, 15.3s]

Predicted Events:
  Event A: [10.1s, 10.4s]  ← Matches Event 1 (IoU = 0.6)
  Event B: [15.0s, 15.2s]  ← Matches Event 2 (IoU = 0.67)
  Event C: [20.0s, 20.2s]  ← False Positive

Results:
  TP = 2 (Events A, B)
  FP = 1 (Event C)
  FN = 0 (all ground truth matched)

  Precision = TP / (TP + FP) = 2 / 3 = 0.667
  Recall = TP / (TP + FN) = 2 / 2 = 1.0
  F1 = 2 * (0.667 * 1.0) / (0.667 + 1.0) = 0.8
```

## Precision

Proportion of predicted events that are correct:

$$
\text{Precision} = \frac{TP}{TP + FP}
$$

**Interpretation**:
- **High Precision**: Few false alarms
- **Low Precision**: Many false detections

**Trade-off**: Increasing detection threshold → higher precision, lower recall

## Recall

Proportion of ground truth events that are detected:

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

**Interpretation**:
- **High Recall**: Most events detected
- **Low Recall**: Many events missed

**Trade-off**: Decreasing detection threshold → higher recall, lower precision

## Implementation

### Computing F1-Score

From [utils/metrics.py](../utils/metrics.py):

```python
def compute_f1_score(predictions, ground_truth, iou_threshold=0.0):
    """
    Compute F1-score using event-based matching.

    Args:
        predictions: List of (start, end) tuples
        ground_truth: List of (start, end) tuples
        iou_threshold: Minimum IoU for match (default: 0.0)

    Returns:
        f1: F1-score
        precision: Precision
        recall: Recall
    """
    # Convert to numpy arrays
    ref = np.array([[gt[0], gt[1]] for gt in ground_truth]).T  # (2, N)
    est = np.array([[pred[0], pred[1]] for pred in predictions]).T  # (2, M)

    # Compute IoU matrix
    iou_matrix = iou(ref, est, method='fast')

    # Match events (maximum bipartite matching)
    matches = match_events(ref, est, min_iou=iou_threshold)

    # Count matches
    tp = len(matches)
    fp = len(predictions) - tp
    fn = len(ground_truth) - tp

    # Compute metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return f1, precision, recall
```

### Fast Intersection Algorithm

Efficiently finds all intersecting event pairs:

```python
def fast_intersect(ref, est):
    """
    Find all intersections between reference and estimated events.

    Complexity: O(N log N + M log M)

    Args:
        ref: (2, N) array of reference events
        est: (2, M) array of estimated events

    Returns:
        matches: List of sets, matches[i] = indices of est that intersect ref[i]
    """
    # Sort by onset and offset times
    ref_on_argsort = np.argsort(ref[0, :])
    ref_off_argsort = np.argsort(ref[1, :])
    est_on_argsort = np.argsort(est[0, :])
    est_off_argsort = np.argsort(est[1, :])

    # Dynamic programming to find intersections
    # ... (see utils/metrics.py for full implementation)
```

**Benefits**:
- Much faster than brute-force $O(N \cdot M)$
- Scales to large numbers of events
- Used in DCASE baseline

## PSDS (Polyphonic Sound Detection Score)

Optional metric for polyphonic scenarios (multiple simultaneous events).

### Definition

PSDS considers multiple operating points (thresholds) and cross-triggers:

$$
\text{PSDS} = \frac{1}{|\Theta|} \sum_{\theta \in \Theta} \text{TPR}(\theta) \cdot (1 - \text{FPR}(\theta))
$$

Where:
- $\Theta$ = set of detection thresholds
- TPR = True Positive Rate (recall)
- FPR = False Positive Rate

**Our Implementation**: Simplified PSDS computation (see [utils/evaluation.py](../utils/evaluation.py))

**When to Use**:
- Polyphonic audio (overlapping calls)
- Comparing across different threshold settings
- More comprehensive evaluation than F1 alone

## Per-Class Metrics

For multi-class evaluation:

```python
for class_name in classes:
    # Get predictions and ground truth for this class
    class_predictions = filter_by_class(predictions, class_name)
    class_ground_truth = filter_by_class(ground_truth, class_name)

    # Compute metrics
    f1, precision, recall = compute_f1_score(
        class_predictions,
        class_ground_truth
    )

    print(f"{class_name}: F1={f1:.3f}, P={precision:.3f}, R={recall:.3f}")
```

**Example Output**:
```
Swainson's_Thrush: F1=0.523, P=0.489, R=0.562
Hermit_Thrush:     F1=0.456, P=0.512, R=0.408
Wood_Thrush:       F1=0.601, P=0.623, R=0.580
Average:           F1=0.527, P=0.541, R=0.517
```

## Confusion Matrix

For N-way classification (training/validation):

```python
from sklearn.metrics import confusion_matrix

# Get predicted and true labels
y_pred = model_predictions.argmax(dim=1)  # (B,)
y_true = ground_truth_labels              # (B,)

# Compute confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Visualize
import matplotlib.pyplot as plt
plt.imshow(cm, cmap='Blues')
plt.colorbar()
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()
```

## Threshold Optimization

F1-score depends on the detection threshold:

```python
def optimize_threshold(predictions_with_scores, ground_truth):
    """
    Find optimal threshold by grid search.

    Args:
        predictions_with_scores: List of (start, end, score) tuples
        ground_truth: List of (start, end) tuples

    Returns:
        best_threshold: Optimal threshold
        best_f1: F1-score at optimal threshold
    """
    thresholds = np.linspace(0.0, 1.0, 101)
    best_f1 = 0.0
    best_threshold = 0.5

    for threshold in thresholds:
        # Filter predictions by threshold
        filtered_preds = [
            (start, end) for start, end, score in predictions_with_scores
            if score >= threshold
        ]

        # Compute F1
        f1, _, _ = compute_f1_score(filtered_preds, ground_truth)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    return best_threshold, best_f1
```

**Visualization**:
```
F1-Score
   ^
   │      ╱‾‾‾\
0.6│     ╱     \___
   │    ╱           \
0.4│   ╱             \
   │  ╱               \
0.2│ ╱                 \__
   │╱
   └──────────────────────> Threshold
   0.0  0.3  0.5  0.7  1.0
        ↑
     Optimal
```

## Evaluation Command

```bash
# Evaluate predictions on validation set
g5 evaluate --pred predictions.csv --dataset val

# Evaluate with custom thresholds
g5 evaluate --pred predictions.csv \
    --dtc-threshold 0.3 \
    --cttc-threshold 0.1
```

**Output**:
```
Evaluation Results:
  F1-Score:  0.527
  Precision: 0.541
  Recall:    0.517
  PSDS:      0.489 (optional)
```

## Interpreting Results

### Good Performance

```
F1 > 0.5, Precision ≈ Recall
```
- Balanced detection
- Good generalization

### High Precision, Low Recall

```
F1 = 0.4, Precision = 0.8, Recall = 0.27
```
- Model is conservative
- Missing many events
- **Fix**: Lower detection threshold or train longer

### Low Precision, High Recall

```
F1 = 0.4, Precision = 0.27, Recall = 0.8
```
- Model is aggressive
- Many false positives
- **Fix**: Higher detection threshold or add regularization

### Both Low

```
F1 = 0.2, Precision = 0.25, Recall = 0.18
```
- Model not learning
- **Fix**: Check data, features, hyperparameters

## Related Pages

- **[Training Guide](Training-Guide)** - How to train models
- **[Post-Processing](Post-Processing)** - Improve metrics with post-processing
- **[Results](Results)** - Performance comparison
- **[DCASE Baseline Comparison](DCASE-Baseline-Comparison)** - Metric differences

---

*F1-score balances precision and recall, providing a single metric to compare few-shot bioacoustic event detection performance.*
