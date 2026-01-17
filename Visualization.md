# Visualization

This page explains the visualization tools for exploring audio segments and their features.

## Overview

Visualization helps:
- **Understand data**: Inspect spectrograms and waveforms
- **Debug issues**: Identify annotation errors or feature extraction problems
- **Communicate results**: Create figures for reports and presentations
- **Gain intuition**: Learn what bird calls look like in spectrograms

## Segment Visualization Tool

The main visualization tool creates multi-panel plots showing waveform, log-mel, and PCEN features.

### Usage

```bash
# Visualize segments from validation set
g5 viz-segments --split val --max-segments 10 --output-dir visualizations

# Visualize segments from training set
g5 viz-segments --split train --max-segments 20 --output-dir train_viz

# Visualize specific folder
g5 viz-segments --split val --folder ME --max-segments 5
```

**Output**: Multi-panel PNG files in the specified output directory

### Command-Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--split` | Dataset split (train, val, test) | val |
| `--folder` | Specific folder to visualize | All folders |
| `--max-segments` | Maximum segments per class | 10 |
| `--output-dir` | Output directory | visualizations/ |

## Visualization Output

### Multi-Panel Plot

Each visualization shows three panels stacked vertically:

```
┌────────────────────────────────────────┐
│  Waveform (Time Domain)                │
│  ~~~~~~~~∧~~~∧∧∧∧~~~∧~~~~~             │
│          ││││││││   │                  │
└────────────────────────────────────────┘
┌────────────────────────────────────────┐
│  Log-Mel Spectrogram                   │
│  Frequency (Hz)                        │
│  11000 ░░░░░░░░░░░░░░░░░░░░░          │
│   6000 ░░░░████████░░░░░░░░           │
│   2000 ░░░░████████░░░░░░░░           │
│      0 ░░░░░░░░░░░░░░░░░░░░           │
│        └──────────────────> Time (s)   │
└────────────────────────────────────────┘
┌────────────────────────────────────────┐
│  PCEN Spectrogram                      │
│  Frequency (Hz)                        │
│  11000 ░░░░░░░░░░░░░░░░░░░░░          │
│   6000 ░░░░████████░░░░░░░░           │
│   2000 ░░░░████████░░░░░░░░           │
│      0 ░░░░░░░░░░░░░░░░░░░░           │
│        └──────────────────> Time (s)   │
└────────────────────────────────────────┘

Filename: BV_file1_segment_001.png
Class: Swainson's Thrush
Time: 10.5s - 10.7s (0.2s duration)
```

### Panel Descriptions

**1. Waveform (Top Panel)**
- Time-domain audio signal
- X-axis: Time (seconds)
- Y-axis: Amplitude (-1 to 1)
- Shows envelope and temporal structure

**2. Log-Mel Spectrogram (Middle Panel)**
- Frequency content over time
- X-axis: Time (seconds)
- Y-axis: Frequency (Hz, mel scale)
- Color: Energy (dB), brighter = louder
- Standard visualization for audio

**3. PCEN Spectrogram (Bottom Panel)**
- Normalized frequency content
- Same axes as log-mel
- Per-Channel Energy Normalization
- Emphasizes transients, suppresses stationary background

## Implementation

### Key Functions

From [viz/segment_visualizer.py](../viz/segment_visualizer.py):

```python
def visualize_segment(segment_data, output_path):
    """
    Create multi-panel visualization of audio segment.

    Args:
        segment_data: Dictionary containing:
            - waveform: Time-domain signal
            - logmel: Log-mel spectrogram
            - pcen: PCEN spectrogram
            - start_time: Segment start (s)
            - end_time: Segment end (s)
            - class_name: Class label
        output_path: Where to save PNG

    Creates:
        3-panel plot (waveform + logmel + PCEN)
    """
    fig = plt.figure(figsize=(12, 8))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1, 2, 2])

    # Panel 1: Waveform
    ax1 = fig.add_subplot(gs[0])
    time_axis = np.linspace(start_time, end_time, len(waveform))
    ax1.plot(time_axis, waveform, linewidth=0.5)
    ax1.set_ylabel('Amplitude')
    ax1.set_title(f'{class_name}: {start_time:.2f}s - {end_time:.2f}s')
    ax1.grid(True, alpha=0.3)

    # Panel 2: Log-Mel
    ax2 = fig.add_subplot(gs[1])
    img = ax2.imshow(
        logmel,
        aspect='auto',
        origin='lower',
        cmap='viridis',
        extent=[start_time, end_time, 0, sr/2]
    )
    ax2.set_ylabel('Frequency (Hz)')
    ax2.set_title('Log-Mel Spectrogram')
    plt.colorbar(img, ax=ax2, label='dB')

    # Panel 3: PCEN
    ax3 = fig.add_subplot(gs[2])
    img = ax3.imshow(
        pcen,
        aspect='auto',
        origin='lower',
        cmap='magma',
        extent=[start_time, end_time, 0, sr/2]
    )
    ax3.set_ylabel('Frequency (Hz)')
    ax3.set_xlabel('Time (s)')
    ax3.set_title('PCEN Spectrogram')
    plt.colorbar(img, ax=ax3, label='PCEN')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
```

### Loading Features

```python
def load_feature_array(wav_path, feature_type):
    """
    Load pre-computed feature array.

    Args:
        wav_path: Path to .wav file
        feature_type: 'logmel' or 'pcen'

    Returns:
        Feature array (n_mels, n_frames)
    """
    feature_path = wav_path.with_name(f"{wav_path.stem}_{feature_type}.npy")
    if feature_path.exists():
        features = np.load(feature_path)
        # Transpose if needed (ensure (n_mels, n_frames))
        if features.shape[0] < features.shape[1]:
            features = features.T
        return features
    return None
```

### Extracting Segments

```python
def extract_segment_from_features(features, start_time, end_time, sr, hop_length):
    """
    Extract time segment from full feature array.

    Args:
        features: Full array (n_mels, n_frames)
        start_time: Start time (s)
        end_time: End time (s)
        sr: Sample rate (Hz)
        hop_length: STFT hop length

    Returns:
        Segment features (n_mels, segment_frames)
    """
    fps = sr / hop_length  # Frames per second
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)

    return features[:, start_frame:end_frame]
```

## Interpreting Visualizations

### Identifying Bird Calls

**Typical Bird Call Pattern**:
```
Frequency
    ^
11k │ ░░░░░░░░░░░░░░░░  (High frequencies: absent or weak)
    │
 6k │ ░░████████░░░░░░  (Mid frequencies: strong harmonics)
    │ ░░████████░░░░░░
 2k │ ░░████████░░░░░░  (Fundamental frequency)
    │
  0 │ ░░░░░░░░░░░░░░░░  (Low frequencies: background)
    └──────────────────> Time
      0.0s    0.2s

Characteristics:
- Clear onset and offset
- Harmonic structure (multiple frequency bands)
- Duration: 100-300ms
- Concentrated energy in specific frequency range
```

**Background Noise**:
```
Frequency
    ^
11k │ ░░░░░░░░░░░░░░░░  (Random, diffuse)
    │ ░░░▒░▒░░▒░░░░░░
 6k │ ░▒░░░░░▒░░░▒░░░
    │ ░░▒░░░░░▒░░░░▒░
 2k │ ░░░░▒░░░░░░▒░░░
    │ ░░░░░░░▒░░░░░░░
  0 │ ░░░░░░░░░░░░░░░░
    └──────────────────> Time

Characteristics:
- No clear structure
- Constant or slowly varying
- Spread across frequencies
- No harmonics
```

### Log-Mel vs PCEN Differences

**Log-Mel**:
- Shows absolute energy
- Background noise visible
- Good for clean recordings

**PCEN**:
- Suppresses stationary background
- Emphasizes transients (calls)
- Better for noisy environments
- Normalizes per frequency channel

**Example Comparison**:
```
Log-Mel (with background noise):
░░░░░░░░░░░░░░░░░░░░
░░░░████████░░░░░░░░  ← Call (but background also bright)
░░░░████████░░░░░░░░
░░░░░░░░░░░░░░░░░░░░  ← Background noise visible

PCEN (noise suppressed):
░░░░░░░░░░░░░░░░░░░░
████████████████░░░░  ← Call (enhanced)
████████████████░░░░
░░░░░░░░░░░░░░░░░░░░  ← Background suppressed
```

## Programmatic Visualization

### Custom Visualization Script

```python
from pathlib import Path
import matplotlib.pyplot as plt
from preprocessing.preprocess import load_audio, waveform_to_logmel, waveform_to_pcen

def visualize_custom_segment(audio_path, start, end):
    """
    Visualize custom audio segment.

    Args:
        audio_path: Path to .wav file
        start: Start time (s)
        end: End time (s)
    """
    # Load audio
    waveform, sr = load_audio(audio_path)

    # Extract segment
    start_sample = int(start * sr)
    end_sample = int(end * sr)
    segment = waveform[start_sample:end_sample]

    # Compute features
    logmel = waveform_to_logmel(segment, sr)
    pcen = waveform_to_pcen(segment, sr)

    # Create figure
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    # Waveform
    time = np.linspace(start, end, len(segment))
    axes[0].plot(time, segment)
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title(f'Segment: {start:.2f}s - {end:.2f}s')

    # Log-Mel
    axes[1].imshow(logmel, aspect='auto', origin='lower', cmap='viridis')
    axes[1].set_ylabel('Mel Bin')
    axes[1].set_title('Log-Mel')

    # PCEN
    axes[2].imshow(pcen, aspect='auto', origin='lower', cmap='magma')
    axes[2].set_ylabel('Mel Bin')
    axes[2].set_xlabel('Frame')
    axes[2].set_title('PCEN')

    plt.tight_layout()
    plt.savefig(f'segment_{start}_{end}.png', dpi=150)
    plt.close()

# Usage
visualize_custom_segment('path/to/audio.wav', start=10.5, end=10.7)
```

### Batch Visualization

```python
def visualize_all_positives(csv_path, output_dir, max_segments=10):
    """
    Visualize all positive events from annotation CSV.

    Args:
        csv_path: Path to annotation CSV
        output_dir: Where to save visualizations
        max_segments: Maximum number to visualize
    """
    import pandas as pd
    from pathlib import Path

    df = pd.read_csv(csv_path)
    pos_events = df[df['Q'] == 'POS'].head(max_segments)

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    for idx, row in pos_events.iterrows():
        audio_path = Path(csv_path).parent / row['Audiofilename']
        start = row['Starttime']
        end = row['Endtime']

        output_path = output_dir / f'event_{idx:03d}.png'
        visualize_custom_segment(audio_path, start, end)
        print(f'Saved: {output_path}')
```

## Common Patterns

### Typical Bird Calls

**Short Call** (100-200ms):
```
████░░░░░░░░
```

**Long Call** (500ms+):
```
████████████████████
```

**Modulated Call** (frequency changes):
```
Freq
  ^
  │  ╱╲
  │ ╱  ╲
  │╱    ╲
  └───────> Time
```

**Pulsed Call** (multiple syllables):
```
████░░████░░████
```

## Tips for Effective Visualization

### 1. Start with Few Segments

```bash
# First, visualize just 5 segments
g5 viz-segments --split val --max-segments 5
```

### 2. Check Different Classes

```bash
# Visualize each class separately
for folder in ME PB PB24; do
    g5 viz-segments --split val --folder $folder --max-segments 10
done
```

### 3. Compare Features

Look at both log-mel and PCEN to understand differences.

### 4. Identify Issues

- **Annotation errors**: Segments without clear calls
- **Feature extraction problems**: Blank or corrupted spectrograms
- **Noise**: Excessive background in log-mel but not PCEN

## Implementation Files

**Visualization Module**:
- [viz/segment_visualizer.py](../viz/segment_visualizer.py) - Main visualization functions

**CLI Command**:
- [main.py](../main.py) - `viz-segments` command

**Preprocessing**:
- [preprocessing/preprocess.py](../preprocessing/preprocess.py) - Feature extraction
- [preprocessing/ann_service.py](../preprocessing/ann_service.py) - Annotation parsing

## Related Pages

- **[Feature Extraction](Feature-Extraction)** - How features are computed
- **[Annotation Format](Annotation-Format)** - CSV format details
- **[Data Loading](Data-Loading)** - How data is loaded
- **[Results](Results)** - Performance results

---

*Visualization helps understand data, debug issues, and communicate results. Start by visualizing a few segments to gain intuition about bird calls in spectrograms.*
