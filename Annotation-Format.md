# Annotation Format

This page describes the CSV annotation format used for training and evaluation datasets.

## Overview

Annotations are stored in CSV files with the same name as their corresponding audio files.

```
Training_Set/BV/
├── BV_file1.wav
├── BV_file1.csv          # Annotations for BV_file1.wav
├── BV_file2.wav
└── BV_file2.csv          # Annotations for BV_file2.wav
```

## Training Set Format (Multi-Class)

### Structure

Training annotations include **multiple classes** with POS (positive), NEG (negative), and UNK (unknown) labels.

**File**: `Training_Set/{folder}/{audio}.csv`

**Columns**:
- `Audiofilename`: Name of the audio file
- `Starttime`: Event start time (seconds)
- `Endtime`: Event end time (seconds)
- `CLASS_1`, `CLASS_2`, ..., `CLASS_N`: One column per class

**Labels**:
- `POS`: Positive example of this class
- `NEG`: Negative example (not this class)
- `UNK`: Unknown/uncertain (can be ignored)

### Example

`Training_Set/BV/BV_file1.csv`:

| Audiofilename | Starttime | Endtime | Swainson's_Thrush | Hermit_Thrush | Wood_Thrush |
|---------------|-----------|---------|-------------------|---------------|-------------|
| BV_file1.wav | 10.5 | 10.7 | POS | NEG | NEG |
| BV_file1.wav | 15.2 | 15.4 | NEG | POS | NEG |
| BV_file1.wav | 20.1 | 20.3 | NEG | NEG | POS |
| BV_file1.wav | 25.0 | 25.2 | UNK | NEG | NEG |

**Interpretation**:
- **Row 1**: Swainson's Thrush call from 10.5-10.7s
- **Row 2**: Hermit Thrush call from 15.2-15.4s
- **Row 3**: Wood Thrush call from 20.1-20.3s
- **Row 4**: Uncertain event at 25.0-25.2s

### Parsing Training Annotations

**File**: `preprocessing/ann_service.py`

```python
def parse_positive_events_train(
    csv_path: str,
    class_name: str,
    padding: float = 0.0
) -> List[Dict]:
    """
    Extract positive events for a specific class from training CSV.

    Args:
        csv_path: Path to annotation CSV
        class_name: Class to extract (column name)
        padding: Additional time padding around events (seconds)

    Returns:
        events: List of {
            'audio_path': str,
            'start_time': float,
            'end_time': float,
            'class': str
        }
    """
    df = pd.read_csv(csv_path)

    # Filter rows where this class is POS
    pos_rows = df[df[class_name] == 'POS']

    events = []
    for _, row in pos_rows.iterrows():
        events.append({
            'audio_path': os.path.join(os.path.dirname(csv_path), row['Audiofilename']),
            'start_time': max(0, row['Starttime'] - padding),
            'end_time': row['Endtime'] + padding,
            'class': class_name
        })

    return events


def parse_negative_events_train(
    csv_path: str,
    class_name: str,
    padding: float = 0.0
) -> List[Dict]:
    """Extract negative events (NEG label) for a class."""
    df = pd.read_csv(csv_path)
    neg_rows = df[df[class_name] == 'NEG']
    # ... similar to parse_positive_events_train
```

**Usage**:
```python
# Get all Swainson's Thrush calls
events = parse_positive_events_train(
    'Training_Set/BV/BV_file1.csv',
    'Swainson\'s_Thrush'
)
# Returns: [
#     {'audio_path': '.../BV_file1.wav', 'start_time': 10.5, 'end_time': 10.7, ...},
# ]

# Get negative examples
neg_events = parse_negative_events_train(
    'Training_Set/BV/BV_file1.csv',
    'Swainson\'s_Thrush'
)
```

## Validation/Evaluation Format (Single-Class)

### Structure

Validation and evaluation annotations include a **single class of interest** per file.

**File**: `Validation_Set/{folder}/{audio}.csv`

**Columns**:
- `Audiofilename`: Name of the audio file
- `Starttime`: Event start time (seconds)
- `Endtime`: Event end time (seconds)
- `Q`: Label (POS or UNK)

**Labels**:
- `POS`: Positive example of the class of interest
- `UNK`: Unknown/uncertain

### Example

`Validation_Set/PB/BUK1_20181011_001004.csv`:

| Audiofilename | Starttime | Endtime | Q |
|---------------|-----------|---------|---|
| BUK1_20181011_001004.wav | 349.012 | 349.104 | POS |
| BUK1_20181011_001004.wav | 351.481 | 351.569 | POS |
| BUK1_20181011_001004.wav | 355.438 | 355.593 | POS |
| BUK1_20181011_001004.wav | 361.082 | 361.325 | POS |
| BUK1_20181011_001004.wav | 362.554 | 362.713 | POS |
| BUK1_20181011_001004.wav | 362.897 | 363.008 | POS |
| BUK1_20181011_001004.wav | 364.235 | 364.339 | POS |
| BUK1_20181011_001004.wav | 366.151 | 366.429 | POS |
| BUK1_20181011_001004.wav | 237.150 | 237.561 | UNK |

**Interpretation**:
- **Rows 1-5**: First 5 POS examples (used as support set in 5-shot)
- **Rows 6-8**: Additional POS examples (to be detected)
- **Row 9**: Uncertain event (can be ignored)

### Five-Shot Constraint

⚠️ **IMPORTANT**: For validation/evaluation, **only the first 5 POS annotations** should be used as support examples.

This simulates the few-shot scenario where you have exactly 5 labeled examples to learn from.

### Parsing Validation Annotations

```python
def parse_positive_events_val(
    csv_path: str,
    first_n: int = None,
    padding: float = 0.0
) -> List[Dict]:
    """
    Extract positive events from validation CSV.

    Args:
        csv_path: Path to annotation CSV
        first_n: If specified, return only first N events (e.g., 5 for support)
        padding: Time padding around events

    Returns:
        events: List of event dictionaries
    """
    df = pd.read_csv(csv_path)

    # Filter POS events
    pos_rows = df[df['Q'] == 'POS']

    # Optionally limit to first N
    if first_n is not None:
        pos_rows = pos_rows.head(first_n)

    events = []
    for _, row in pos_rows.iterrows():
        events.append({
            'audio_path': os.path.join(os.path.dirname(csv_path), row['Audiofilename']),
            'start_time': max(0, row['Starttime'] - padding),
            'end_time': row['Endtime'] + padding,
        })

    return events


def parse_negative_events_val(
    csv_path: str,
    first_n_pos: int = 5,
    n_samples: int = 150
) -> List[Dict]:
    """
    Sample negative examples from unlabeled regions.

    Args:
        csv_path: Path to annotation CSV
        first_n_pos: Number of POS examples to exclude (support set)
        n_samples: Number of negative samples to return

    Returns:
        neg_events: Sampled negative examples
    """
    # Get all POS events
    df = pd.read_csv(csv_path)
    pos_events = df[df['Q'] == 'POS']

    # Get audio duration
    audio_path = os.path.join(os.path.dirname(csv_path), df['Audiofilename'].iloc[0])
    duration = librosa.get_duration(filename=audio_path)

    # Create list of unlabeled time ranges
    # (excluding first N POS events and their neighborhoods)
    unlabeled_ranges = compute_unlabeled_ranges(pos_events[:first_n_pos], duration)

    # Sample from unlabeled ranges
    neg_events = sample_from_ranges(unlabeled_ranges, n_samples, seg_len=0.2)

    return neg_events
```

**Usage**:
```python
# Get first 5 POS (support set)
support = parse_positive_events_val('Validation_Set/PB/audio.csv', first_n=5)

# Get remaining POS (to be detected)
all_pos = parse_positive_events_val('Validation_Set/PB/audio.csv')
to_detect = all_pos[5:]  # Skip first 5

# Get negative examples
negatives = parse_negative_events_val('Validation_Set/PB/audio.csv', n_samples=150)
```

## Time Format

All times are in **seconds** (float).

**Examples**:
- `10.5` = 10.5 seconds
- `349.012` = 349 seconds + 12 milliseconds

**Precision**: Typically 3 decimal places (~1ms resolution)

## Handling UNK Labels

Unknown labels indicate annotator uncertainty. You can:

**Option 1: Ignore completely**
```python
# Only use POS and NEG
df = df[df['CLASS_1'].isin(['POS', 'NEG'])]
```

**Option 2: Treat as NEG**
```python
# Replace UNK with NEG
df['CLASS_1'] = df['CLASS_1'].replace('UNK', 'NEG')
```

**Our implementation**: **Ignores UNK** (Option 1)

## Event Duration Statistics

### Training Set

Typical event durations:
- **Birds**: 100-500ms
- **Mammals**: 200-1000ms

From our configuration:
```yaml
train_param:
  seg_len: 0.2  # 200ms segments
```

This covers most events, with some padding.

### Handling Variable Duration

**Short events (< 200ms)**:
- Zero-pad to 200ms
- Or extract larger context window

**Long events (> 200ms)**:
- Extract multiple overlapping segments
- Or use center 200ms

**Implementation**:
```python
def resize_segment(segment: np.ndarray, target_frames: int) -> np.ndarray:
    """
    Resize segment to target length.

    Args:
        segment: (n_mels, frames)
        target_frames: Desired number of frames

    Returns:
        resized: (n_mels, target_frames)
    """
    current_frames = segment.shape[1]

    if current_frames < target_frames:
        # Pad with zeros
        pad_width = ((0, 0), (0, target_frames - current_frames))
        return np.pad(segment, pad_width, mode='constant')
    elif current_frames > target_frames:
        # Center crop
        start = (current_frames - target_frames) // 2
        return segment[:, start:start+target_frames]
    else:
        return segment
```

## Class Names

### Training Set

Class names are CSV column names (after timestamp columns).

**Extract all classes from a CSV**:
```python
df = pd.read_csv('Training_Set/BV/BV_file1.csv')
class_columns = [col for col in df.columns if col not in ['Audiofilename', 'Starttime', 'Endtime']]
# Returns: ['Swainson\'s_Thrush', 'Hermit_Thrush', 'Wood_Thrush', ...]
```

### Validation/Evaluation Set

Class of interest is **implicit** (not specified in CSV).

The same class appears across all rows in a single file.

## File Naming Convention

**Pattern**: `{audio_name}.csv` matches `{audio_name}.wav`

**Examples**:
- `BV_file1.wav` → `BV_file1.csv`
- `BUK1_20181011_001004.wav` → `BUK1_20181011_001004.csv`

**Important**: Exact match required (case-sensitive).

## Validation Example

### Checking Annotation Validity

```python
import pandas as pd
import os

def validate_annotation_file(csv_path: str):
    """Validate annotation CSV format."""
    # 1. Check file exists
    assert os.path.exists(csv_path), f"File not found: {csv_path}"

    # 2. Load CSV
    df = pd.read_csv(csv_path)

    # 3. Check required columns
    required = ['Audiofilename', 'Starttime', 'Endtime']
    for col in required:
        assert col in df.columns, f"Missing column: {col}"

    # 4. Check time values
    assert (df['Starttime'] >= 0).all(), "Negative start times"
    assert (df['Endtime'] > df['Starttime']).all(), "End time <= start time"

    # 5. Check audio file exists
    audio_path = os.path.join(os.path.dirname(csv_path), df['Audiofilename'].iloc[0])
    assert os.path.exists(audio_path), f"Audio file not found: {audio_path}"

    # 6. Check labels (training vs validation)
    if 'Q' in df.columns:
        # Validation format
        assert df['Q'].isin(['POS', 'UNK']).all(), "Invalid Q labels"
    else:
        # Training format
        class_cols = [c for c in df.columns if c not in required]
        for col in class_cols:
            assert df[col].isin(['POS', 'NEG', 'UNK']).all(), f"Invalid labels in {col}"

    print(f"✓ {csv_path} is valid")

# Usage
validate_annotation_file('Training_Set/BV/BV_file1.csv')
validate_annotation_file('Validation_Set/PB/audio.csv')
```

## Common Issues

### Issue: "Audio file not found"

**Cause**: Audiofilename column doesn't match actual filename

**Solution**: Check exact filename (case-sensitive)
```bash
ls Training_Set/BV/*.wav
# Compare with CSV Audiofilename column
```

### Issue: "No POS events found"

**Cause**: Wrong class name or all events are UNK

**Solution**: Check class names
```python
df = pd.read_csv('Training_Set/BV/BV_file1.csv')
print(df.columns)
print(df['CLASS_NAME'].value_counts())
```

### Issue: "Time out of bounds"

**Cause**: End time exceeds audio duration

**Solution**: Clip to audio duration
```python
import librosa
duration = librosa.get_duration(filename='audio.wav')
df['Endtime'] = df['Endtime'].clip(upper=duration)
```

## Best Practices

### 1. Always Validate Annotations

Before training, check a few files:
```bash
python -c "
from preprocessing.ann_service import parse_positive_events_train
events = parse_positive_events_train('Training_Set/BV/BV_file1.csv', 'CLASS_1')
print(f'Found {len(events)} events')
print(events[0])  # Print first event
"
```

### 2. Handle Edge Cases

- Events at audio boundaries (0s or end)
- Very short events (< 50ms)
- Overlapping events

### 3. Consistent Parsing

Use `ann_service.py` functions for all annotation parsing:
- ✅ Consistent padding
- ✅ Error handling
- ✅ Path resolution

## Related Pages

- **[Dataset Info](Dataset-Info)** - Dataset statistics and structure
- **[Data Loading](Data-Loading)** - How annotations are used in training
- **[Feature Extraction](Feature-Extraction)** - Converting annotated segments to features
- **[Episodic Training](Episodic-Training)** - How annotations are sampled for episodes

## Code References

- **Annotation Service**: [`preprocessing/ann_service.py`](../preprocessing/ann_service.py)
- **Training Dataset**: [`preprocessing/sequence_data/dynamic_pcen_dataset.py`](../preprocessing/sequence_data/dynamic_pcen_dataset.py)
- **Test Dataset**: [`preprocessing/sequence_data/test_loader_ada_seglen_better_neg_v2.py`](../preprocessing/sequence_data/test_loader_ada_seglen_better_neg_v2.py)

---

*The annotation format follows DCASE standards with multi-class training annotations and single-class validation/test annotations for the few-shot learning paradigm.*
