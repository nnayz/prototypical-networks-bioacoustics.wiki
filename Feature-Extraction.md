# Feature Extraction

This page explains how audio files are converted into features (log-mel spectrograms and PCEN) for model training.

## Overview

Feature extraction is the process of converting raw audio waveforms into time-frequency representations that neural networks can process effectively.

```
┌─────────────────────────────────────────────────────────────────┐
│                  FEATURE EXTRACTION PIPELINE                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Audio File (.wav)                                              │
│       ↓                                                         │
│  Load & Resample (22050 Hz)                                     │
│       ↓                                                         │
│  Short-Time Fourier Transform (STFT)                            │
│       ↓                                                         │
│  Mel Filterbank (128 bins, 50-11025 Hz)                         │
│       ↓                                                         │
│  ┌─────────────────┬─────────────────┐                         │
│  │                 │                 │                         │
│  ▼                 ▼                 │                         │
│  Log Scale        PCEN              │                         │
│  │                 │                 │                         │
│  ▼                 ▼                 │                         │
│  logmel.npy       pcen.npy          │                         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Feature Types

### 1. Log-Mel Spectrogram

**What it is**: Time-frequency representation using logarithmic mel-scaled frequency bins.

**Process**:
1. **STFT**: Convert time-domain to frequency-domain
2. **Mel Filterbank**: Apply perceptually-motivated frequency scale
3. **Log Scale**: Compress dynamic range

**Formula**:
$$\text{LogMel}(t, f) = \log(1 + \text{MelSpec}(t, f))$$

**Properties**:
- ✅ Perceptually motivated (matches human hearing)
- ✅ Compresses large dynamic range
- ✅ Standard in audio processing
- ⚠️ Sensitive to background noise

### 2. PCEN (Per-Channel Energy Normalization)

**What it is**: Adaptive normalization that's more robust to noise than log-mel.

**Process**:
1. **STFT + Mel Filterbank** (same as log-mel)
2. **Adaptive Gain Control**: Normalize by local statistics
3. **Dynamic Range Compression**: Stabilize across varying volumes

**Formula**:
$$\text{PCEN}(t, f) = \left(\frac{E(t,f)}{(\epsilon + M(t,f))^{\alpha}} + \delta\right)^r - \delta^r$$

Where:
- $E(t,f)$ = Mel spectrogram energy
- $M(t,f)$ = Smoothed energy estimate
- $\alpha$ = Gain normalization strength (0.98)
- $\delta$ = Bias term (2.0)
- $r$ = Root compression (0.5)

**Properties**:
- ✅ Robust to background noise
- ✅ Adaptive to recording conditions
- ✅ Better for bioacoustics (varying SNR)
- ⚠️ Slightly more computation

**When to use**:
- **Log-Mel**: Clean recordings, general purpose
- **PCEN**: Noisy field recordings, varying volumes (recommended for bioacoustics)

## Implementation

### Audio Loading

**File**: `preprocessing/preprocess.py`

```python
def load_audio(path: str, sr: int = 22050) -> np.ndarray:
    """
    Load audio file and convert to mono at specified sample rate.

    Args:
        path: Path to audio file
        sr: Target sample rate (default: 22050 Hz)

    Returns:
        waveform: Audio samples normalized to [-1, 1]
    """
    # Load with librosa (handles multiple formats)
    waveform, _ = librosa.load(path, sr=sr, mono=True)

    # Normalize amplitude
    if np.max(np.abs(waveform)) > 0:
        waveform = waveform / np.max(np.abs(waveform))

    return waveform
```

### Log-Mel Extraction

```python
def waveform_to_logmel(
    waveform: np.ndarray,
    sr: int = 22050,
    n_fft: int = 1024,
    n_mels: int = 128,
    hop_length: int = 256,
    f_min: float = 50.0,
    f_max: float = 11025.0
) -> np.ndarray:
    """
    Convert waveform to log-mel spectrogram.

    Args:
        waveform: Audio samples
        sr: Sample rate
        n_fft: FFT window size
        n_mels: Number of mel frequency bins
        hop_length: STFT hop length
        f_min: Minimum frequency
        f_max: Maximum frequency

    Returns:
        logmel: Log-mel spectrogram (n_mels, time_steps)
    """
    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=f_min,
        fmax=f_max,
        power=2.0  # Power spectrogram
    )

    # Convert to log scale
    logmel = librosa.power_to_db(mel_spec, ref=np.max)

    return logmel
```

### PCEN Extraction

```python
def waveform_to_pcen(
    waveform: np.ndarray,
    sr: int = 22050,
    n_fft: int = 1024,
    n_mels: int = 128,
    hop_length: int = 256,
    f_min: float = 50.0,
    f_max: float = 11025.0
) -> np.ndarray:
    """
    Convert waveform to PCEN features.

    Args:
        Same as waveform_to_logmel

    Returns:
        pcen: PCEN features (n_mels, time_steps)
    """
    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=f_min,
        fmax=f_max,
        power=2.0
    )

    # Apply PCEN
    pcen = librosa.pcen(
        mel_spec,
        sr=sr,
        hop_length=hop_length,
        gain=0.98,      # α
        bias=2.0,       # δ
        power=0.5,      # r
        time_constant=0.4,
        eps=1e-6
    )

    return pcen
```

## Configuration Parameters

From `conf/config.yaml`:

```yaml
features:
  sr: 22050          # Sample rate (Hz)
  n_fft: 1024        # FFT window size (samples)
  n_mels: 128        # Mel frequency bins
  hop_mel: 256       # Hop length (samples)
  f_min: 50          # Min frequency (Hz)
  f_max: 11025       # Max frequency (Hz, sr/2)
  feature_types: logmel  # logmel, pcen, or logmel@pcen
```

**Parameter Details**:

| Parameter | Value | Time/Freq Resolution | Notes |
|-----------|-------|---------------------|-------|
| `sr` | 22050 Hz | - | Standard for speech/bioacoustics |
| `n_fft` | 1024 | ~46ms window | Power of 2, typical value |
| `hop_mel` | 256 | ~12ms hop | 75% overlap (n_fft/4) |
| `n_mels` | 128 | ~86 Hz/bin | Standard for audio tasks |
| `f_min` | 50 Hz | - | Removes very low frequencies |
| `f_max` | 11025 Hz | - | Nyquist frequency (sr/2) |

**Time resolution**: `hop_mel / sr = 256 / 22050 ≈ 11.6 ms` per frame

**Frequency resolution**: `(f_max - f_min) / n_mels ≈ 86 Hz` per mel bin (non-linear)

## Feature Export Process

### Command

```bash
# Export both logmel and PCEN for all splits
g5 export-features --split all --type logmel@pcen

# Export only logmel
g5 export-features --split train --type logmel

# Force re-export (overwrite existing)
g5 export-features --split all --force
```

### Process Flow

**File**: `preprocessing/feature_export.py`

```python
def export_features(split: str, feature_types: list, force: bool):
    """
    Export features for all audio files in a split.

    Process:
    1. Collect all .wav files
    2. For each file:
       a. Check if .npy already exists (skip if not force)
       b. Load audio
       c. Extract features
       d. Save as .npy
    3. Verify all files processed
    """
    # Collect audio files
    audio_files = collect_wav_files(split)

    for audio_path in audio_files:
        for feature_type in feature_types:
            npy_path = audio_path.replace('.wav', f'_{feature_type}.npy')

            # Skip if exists and not forcing
            if os.path.exists(npy_path) and not force:
                continue

            # Load audio
            waveform = load_audio(audio_path)

            # Extract features
            if feature_type == 'logmel':
                features = waveform_to_logmel(waveform, ...)
            elif feature_type == 'pcen':
                features = waveform_to_pcen(waveform, ...)

            # Save as numpy array
            np.save(npy_path, features)
```

### Output Structure

```
Training_Set/
  BV/
    BV_file1.wav
    BV_file1_logmel.npy    # Created (128, T)
    BV_file1_pcen.npy      # Created (128, T)
    BV_file1.csv           # Annotations (unchanged)
```

**Array shape**: `(n_mels, time_steps)`
- `n_mels`: 128 (frequency bins)
- `time_steps`: Depends on audio length

**Example**: 10-second audio
- Samples: 10 × 22050 = 220,500
- Frames: 220,500 / 256 ≈ 861
- Shape: (128, 861)

## Segment Extraction

During training, we extract fixed-length segments from full-audio features.

```python
def extract_logmel_segment(
    audio_path: str,
    start_time: float,
    end_time: float,
    feature_type: str = 'logmel'
) -> np.ndarray:
    """
    Extract features for a specific time segment.

    Args:
        audio_path: Path to audio file
        start_time: Segment start (seconds)
        end_time: Segment end (seconds)
        feature_type: 'logmel' or 'pcen'

    Returns:
        segment_features: (n_mels, seg_frames)
    """
    # Load pre-computed features
    npy_path = audio_path.replace('.wav', f'_{feature_type}.npy')
    features = np.load(npy_path)  # (128, T)

    # Convert time to frame indices
    hop_length = 256
    sr = 22050
    start_frame = int(start_time * sr / hop_length)
    end_frame = int(end_time * sr / hop_length)

    # Extract segment
    segment = features[:, start_frame:end_frame]

    return segment
```

## Visualization

### Comparing Log-Mel vs PCEN

```python
import matplotlib.pyplot as plt

# Load both features
logmel = np.load('audio_logmel.npy')
pcen = np.load('audio_pcen.npy')

# Plot
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Log-mel
axes[0].imshow(logmel, aspect='auto', origin='lower', cmap='viridis')
axes[0].set_title('Log-Mel Spectrogram')
axes[0].set_ylabel('Mel Frequency Bin')

# PCEN
axes[1].imshow(pcen, aspect='auto', origin='lower', cmap='viridis')
axes[1].set_title('PCEN Features')
axes[1].set_ylabel('Mel Frequency Bin')
axes[1].set_xlabel('Time Frame')

plt.tight_layout()
plt.savefig('features_comparison.png')
```

→ **[Visualization](Visualization)** for visualization tools

## Storage Considerations

### Disk Space

**Per audio file** (approximate):
- 10 sec audio: ~2 MB (.wav) + 0.4 MB (logmel.npy) + 0.4 MB (pcen.npy)
- 1 hour audio: ~12 MB (.wav) + 2.4 MB (logmel.npy) + 2.4 MB (pcen.npy)

**Full dataset**:
- Training Set (21 hours): ~50 MB (logmel) + 50 MB (pcen)
- Validation Set (5 hours): ~12 MB (logmel) + 12 MB (pcen)
- Evaluation Set (42 hours): ~100 MB (logmel) + 100 MB (pcen)
- **Total**: ~324 MB for all features

### Memory

**During training** (per batch):
- Batch size: 100 segments (10-way 5-shot with 5 queries)
- Segment length: 0.2 sec ≈ 17 frames
- Memory per batch: 100 × 128 × 17 × 4 bytes ≈ 0.87 MB

Very manageable for modern GPUs.

## Best Practices

### 1. Export Once, Use Many Times

```bash
# Export features once
g5 export-features --split all --type logmel@pcen

# Then train multiple times without re-extracting
g5 train v1 --exp-name exp1
g5 train v1 --exp-name exp2 arch.training.lr=0.0005
```

### 2. Check Features Before Training

```bash
# Always verify features exist
g5 check-features --split all

# If missing, export
g5 export-features --split all
```

### 3. Choose Feature Type Wisely

```bash
# For clean recordings
features.feature_types=logmel

# For noisy field recordings (recommended)
features.feature_types=pcen

# To compare both
features.feature_types=logmel@pcen
```

### 4. Don't Version Control Features

Add to `.gitignore`:
```
*.npy
outputs/
```

Features are derived from audio and can be regenerated.

## Troubleshooting

### Issue: Features take too long to extract

**Solution**: Use multiprocessing (future enhancement)

### Issue: Out of disk space

**Solution**:
- Export only one feature type
- Delete old experiments
- Use external storage

### Issue: Features don't match audio length

**Cause**: Different hop_length in config vs extraction

**Solution**: Re-export with correct config

## Related Pages

- **[Configuration](Configuration)** - Feature parameters
- **[Data Loading](Data-Loading)** - How features are loaded during training
- **[CLI Reference](CLI-Reference)** - Feature extraction commands
- **[Workflow](Workflow)** - When to extract features

## References

1. **Librosa**: McFee, B., et al. (2015). librosa: Audio and Music Signal Analysis in Python.
2. **PCEN**: Wang, Y., et al. (2017). Trainable Frontend For Robust and Far-Field Keyword Spotting. *ICASSP 2017*.
3. **Mel Scale**: Stevens, S. S., Volkmann, J., & Newman, E. B. (1937). A scale for the measurement of the psychological magnitude pitch.

---

*Feature extraction transforms raw audio into representations suitable for neural networks, with PCEN providing better robustness for noisy bioacoustic recordings.*
