# Post-Processing

Post-processing techniques can improve detection performance by filtering spurious predictions and merging nearby events.

## Overview

Raw model predictions often contain:
- **Short spurious detections** (noise artifacts)
- **Fragmented events** (single call detected as multiple segments)
- **Low-confidence false positives**

Post-processing addresses these issues without retraining.

## Fixed-Length Filtering

Remove predictions shorter than a threshold based on support set duration.

### Algorithm

```python
def post_processing(val_path, evaluation_file, new_evaluation_file,
                    n_shots=5, threshold=0.6):
    """
    Remove events shorter than 60% of minimum support duration.

    Args:
        val_path: Validation set path
        evaluation_file: Raw predictions CSV
        new_evaluation_file: Filtered predictions CSV
        n_shots: Number of support examples (5)
        threshold: Duration threshold (0.6 = 60%)

    Steps:
        1. For each audio file, find minimum duration among first 5 POS examples
        2. Remove predictions shorter than threshold * min_duration
        3. Save filtered predictions
    """
    # Build duration dictionary
    dict_duration = {}
    for audio_file in audio_files:
        annotations = read_annotations(audio_file)
        first_5_pos = annotations[:n_shots]  # First 5 POS examples
        min_duration = min([event.end - event.start for event in first_5_pos])
        dict_duration[audio_file] = min_duration

    # Filter predictions
    filtered_predictions = []
    for prediction in predictions:
        audio_file = prediction.audio_file
        duration = prediction.end - prediction.start
        min_dur = dict_duration[audio_file]

        if duration >= threshold * min_dur:
            filtered_predictions.append(prediction)

    return filtered_predictions
```

**Implementation**: [utils/post_proc.py:8-62](../utils/post_proc.py#L8-L62)

### Example

```
Audio: bird_call.wav
Support examples (first 5 POS):
  Event 1: 0.2s duration
  Event 2: 0.15s duration  ← Minimum
  Event 3: 0.25s duration
  Event 4: 0.18s duration
  Event 5: 0.22s duration

Threshold: 0.6 × 0.15s = 0.09s

Raw Predictions:
  Pred A: 0.18s duration ✓ Keep (>= 0.09s)
  Pred B: 0.05s duration ✗ Remove (< 0.09s)
  Pred C: 0.22s duration ✓ Keep (>= 0.09s)

Filtered Predictions: [A, C]
```

**Benefits**:
- Removes noise artifacts
- Adapts to each audio file's characteristics
- Based on support set (task-specific)

**Limitations**:
- May remove genuine short events
- Assumes support set is representative

## Median Filtering

Smooth prediction scores over time using median filter.

### Algorithm

```python
def median_filter_detections(predictions, window_size=5):
    """
    Apply median filter to smooth prediction scores.

    Args:
        predictions: Time series of prediction scores
        window_size: Filter window size (default: 5 frames)

    Returns:
        Smoothed predictions
    """
    import scipy.ndimage

    # Apply 1D median filter
    smoothed = scipy.ndimage.median_filter(predictions, size=window_size)

    return smoothed
```

**Visualization**:
```
Raw Predictions:
Score
  ^
1 │  █     █
  │  █  █  █  █
0 │█▄█▄▄█▄▄█▄▄█───────> Time
  └────────────────────

After Median Filter (window=5):
Score
  ^
1 │  ███████
  │ █       █
0 │█         ██────────> Time
  └────────────────────
```

**Benefits**:
- Removes isolated spikes
- Smooths noisy predictions
- Preserves event boundaries

## Event Merging

Merge nearby predictions into single events.

### Algorithm

```python
def merge_consecutive_events(events, collar_threshold=0.1):
    """
    Merge events separated by less than collar_threshold.

    Args:
        events: List of (start, end) tuples
        collar_threshold: Maximum gap to merge (seconds)

    Returns:
        Merged events
    """
    if not events:
        return []

    # Sort by start time
    events = sorted(events, key=lambda x: x[0])

    merged = [events[0]]
    for current in events[1:]:
        last = merged[-1]

        # Check if events should be merged
        gap = current[0] - last[1]
        if gap <= collar_threshold:
            # Merge: extend last event to cover current
            merged[-1] = (last[0], max(last[1], current[1]))
        else:
            # Keep separate
            merged.append(current)

    return merged
```

**Example**:
```
Collar threshold: 0.1s

Raw Events:
  Event A: [10.0s, 10.2s]
  Event B: [10.25s, 10.4s]  ← Gap = 0.05s < 0.1s
  Event C: [10.5s, 10.7s]   ← Gap = 0.1s = 0.1s
  Event D: [11.0s, 11.2s]   ← Gap = 0.3s > 0.1s

Merged Events:
  Event AB: [10.0s, 10.4s]  ← A+B merged
  Event C:  [10.5s, 10.7s]  ← C+B merged
  Event D:  [11.0s, 11.2s]  ← D separate
```

**Benefits**:
- Reduces fragmentation
- Closer to human annotations
- Improves F1-score

**Tuning**:
- **collar_threshold = 0.05s**: Conservative (few merges)
- **collar_threshold = 0.2s**: Aggressive (many merges)
- **Optimal**: Depends on call structure (try 0.1-0.2s)

## Adaptive Threshold Optimization

Find optimal detection threshold via grid search.

### Algorithm

```python
def adaptive_threshold_optimization(predictions, ground_truth):
    """
    Find threshold that maximizes F1-score.

    Args:
        predictions: List of (start, end, score) tuples
        ground_truth: List of (start, end) tuples

    Returns:
        best_threshold: Optimal threshold
        best_f1: F1-score at best threshold
    """
    thresholds = np.linspace(0.0, 1.0, 101)
    best_f1 = 0.0
    best_threshold = 0.5

    for threshold in thresholds:
        # Filter predictions
        filtered = [(s, e) for s, e, score in predictions if score >= threshold]

        # Compute F1
        f1, _, _ = compute_f1_score(filtered, ground_truth)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    return best_threshold, best_f1
```

**Visualization**:
```
F1-Score vs Threshold:

F1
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
   Optimal (0.35)
```

**Benefits**:
- Finds best threshold for each dataset
- Maximizes F1-score
- No manual tuning

**Limitations**:
- Requires validation set
- May overfit to validation data
- Optimal threshold varies by dataset

## Combined Post-Processing Pipeline

Apply all techniques in sequence:

```python
def post_process_predictions(predictions, ground_truth, val_path):
    """
    Complete post-processing pipeline.

    Steps:
        1. Adaptive threshold optimization
        2. Filter by duration
        3. Median filtering
        4. Event merging

    Args:
        predictions: Raw model predictions with scores
        ground_truth: Ground truth annotations
        val_path: Validation set path

    Returns:
        processed_predictions: Final predictions
    """
    # 1. Optimize threshold
    threshold, _ = adaptive_threshold_optimization(predictions, ground_truth)
    filtered_preds = [(s, e) for s, e, score in predictions if score >= threshold]

    # 2. Duration filtering
    filtered_preds = post_processing(
        val_path,
        filtered_preds,
        n_shots=5,
        threshold=0.6
    )

    # 3. Median filtering (on scores)
    # ... (applied to score time series before thresholding)

    # 4. Event merging
    merged_preds = merge_consecutive_events(filtered_preds, collar_threshold=0.1)

    return merged_preds
```

## Usage

### Command-Line

```bash
# Post-process predictions
python utils/post_proc.py \
    --val-path /data/Validation_Set \
    --eval-file predictions_raw.csv \
    --output-file predictions_filtered.csv \
    --threshold 0.6
```

### Programmatic

```python
from utils.post_proc import post_processing, merge_consecutive_events

# Load predictions
predictions = load_predictions('predictions_raw.csv')

# Filter by duration
predictions = post_processing(
    val_path='/data/Validation_Set',
    evaluation_file=predictions,
    new_evaluation_file='filtered.csv',
    threshold=0.6
)

# Merge nearby events
predictions = merge_consecutive_events(predictions, collar_threshold=0.1)

# Save final predictions
save_predictions(predictions, 'predictions_final.csv')
```

## Tuning Post-Processing Parameters

### Duration Threshold

```python
# Conservative (keep more predictions)
threshold = 0.5  # 50% of min duration

# Moderate (default)
threshold = 0.6  # 60% of min duration

# Aggressive (remove more)
threshold = 0.8  # 80% of min duration
```

**Effect on Metrics**:
- Lower threshold → Higher recall, lower precision
- Higher threshold → Lower recall, higher precision

### Collar Threshold

```python
# Conservative (less merging)
collar = 0.05  # 50ms gap

# Moderate (default)
collar = 0.1   # 100ms gap

# Aggressive (more merging)
collar = 0.2   # 200ms gap
```

**Effect on Metrics**:
- Smaller collar → More events (higher recall)
- Larger collar → Fewer events (higher precision)

## Performance Impact

Typical improvements from post-processing:

| Metric | Raw | Post-Processed | Improvement |
|--------|-----|----------------|-------------|
| F1 | 0.42 | 0.48 | +14% |
| Precision | 0.35 | 0.45 | +29% |
| Recall | 0.52 | 0.51 | -2% |

**Trade-off**: Post-processing typically improves precision at slight cost to recall, resulting in net F1 gain.

## Implementation Files

**Post-Processing**:
- [utils/post_proc.py](../utils/post_proc.py) - Duration filtering
- [utils/evaluation.py](../utils/evaluation.py) - Full evaluation pipeline

**Metrics**:
- [utils/metrics.py](../utils/metrics.py) - F1, IoU computation

## Related Pages

- **[Evaluation Metrics](Evaluation-Metrics)** - Understanding F1, precision, recall
- **[Training Guide](Training-Guide)** - Training models
- **[Results](Results)** - Performance with/without post-processing

---

*Post-processing improves detection performance by removing spurious predictions and merging fragmented events, typically improving F1-score by 10-20%.*
