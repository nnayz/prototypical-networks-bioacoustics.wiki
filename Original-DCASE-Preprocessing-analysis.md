# DETAILED FEATURE EXTRACTION WALKTHROUGH

## Overview
The feature extraction process converts raw WAV audio files into PCEN (Per-Channel Energy Normalization) features that can be fed to the neural network. This document provides step-by-step computational details.

---

## PHASE 1: RAW AUDIO LOADING

### Step 1.1: Load WAV File
**Code Location:** `baselines/deep_learning/Feature_extract.py` (line 116-118)
```python
def extract_feature(audio_path, feat_extractor, conf):
    y, fs = librosa.load(audio_path, sr=conf.features.sr)
    # y,fs = librosa.load(audio_path,sr=22050)
```

**What happens:**
- `librosa.load()` reads the WAV file from disk
- Audio is resampled to `sr=22050 Hz` (standard sample rate for speech/audio)
- Output: `y` = array of float values (audio samples), `fs` = actual sample rate

**Example:**
```
Input:  audio.wav (44100 Hz stereo, 5 seconds)
        ├─ Read and convert to mono
        └─ Resample from 44100 Hz → 22050 Hz
Output: y = array of shape (110250,) = 22050 * 5
        fs = 22050
```

### Step 1.2: Audio Scaling
**Code Location:** `baselines/deep_learning/Feature_extract.py` (line 119-120)
```python
y = y * (2**32)
# Scale audio by 2^32 = 4,294,967,296
pcen = feat_extractor.extract_feature(y)
```

**Why?**
- Librosa.pcen() expects audio in a specific range for optimal numerical computation
- Scaling by 2^32 converts normalized [-1, 1] range to larger values
- Helps with numerical stability in PCEN computation

**Example:**
```
Before:  y = [-0.5, -0.25, 0.0, 0.25, 0.5]
After:   y = [-2147483648, -1073741824, 0, 1073741824, 2147483648]
```

---

## PHASE 2: MEL-SPECTROGRAM EXTRACTION

### Step 2.1: Compute Mel-Spectrogram
**Code Location:** `baselines/deep_learning/Feature_extract.py` (line 106-111)
```python
class Feature_Extractor():
    def extract_feature(self, audio):
        mel_spec = librosa.feature.melspectrogram(
            audio,
            sr=self.sr,              # 22050 Hz
            n_fft=self.n_fft,        # 1024
            hop_length=self.hop,     # 256
            n_mels=self.n_mels,      # 128
            fmax=self.fmax           # 11025
        )
        # mel_spec is now shape (128, time_steps)
```

**Detailed breakdown of what `melspectrogram()` does:**

#### 2.1.1: Windowing
```
Step 1: Divide audio into overlapping frames
┌─────────────────────────────────────────────────────────┐
│ Audio signal: 110250 samples (5 seconds @ 22050 Hz)    │
└─────────────────────────────────────────────────────────┘

Frame parameters:
  - n_fft = 1024 samples
  - hop_length = 256 samples
  - Window function = Hann window (default)
  
Number of frames:
  n_frames = (110250 - 1024) / 256 + 1 = 430 frames
  Time resolution: 256 / 22050 = 11.6 ms per frame
```

**Visual:**
```
Audio timeline (0 to 5 seconds):
│●●●●●│●●●●●│●●●●●│...
└─Frame 1──┘
    └─Frame 2──┘
        └─Frame 3──┘

Frame 1: samples [0:1024]
Frame 2: samples [256:1280]
Frame 3: samples [512:1536]
...
```

#### 2.1.2: FFT Computation
```
Step 2: Apply FFT to each frame
For each frame:
  1. Apply Hann window function
  2. Compute FFT (1024-point Fast Fourier Transform)
  3. Take magnitude: |FFT| = sqrt(real² + imag²)
  4. Compute power: power_spec = |FFT|² / n_fft
  
Output: Power spectrogram
  Shape: (1024 frequency bins, 430 time steps)
  Range: [0, max_power] (non-negative)
```

#### 2.1.3: Mel-Scale Filterbank
```
Step 3: Convert linear frequency scale to mel-scale
Linear frequency (Hz):
  ├─ 0 Hz      (no sound)
  ├─ 100 Hz    (low frequency)
  ├─ 5000 Hz   (mid frequency)
  ├─ 11025 Hz  (high frequency - fmax)
  └─ 11050 Hz  (Nyquist frequency = sr/2)

Mel-scale (perceptual):
  ├─ 0 Mel
  ├─ 200 Mel    (≈ 100 Hz)
  ├─ 2000 Mel   (≈ 5000 Hz)
  ├─ 3000 Mel   (≈ 11025 Hz)
  └─ (non-linear mapping)

Why Mel-scale?
  - Human ear perception is non-linear
  - We are better at distinguishing between 100-200 Hz
    than 10000-10100 Hz
  - Mel-scale gives more resolution at lower frequencies
```

**128 Mel-filters:**
```
128 triangular filters distributed across mel-scale
Filter 1:   covers ~0-150 Hz
Filter 64:  covers ~5000-6000 Hz
Filter 128: covers ~10000-11025 Hz

Each filter multiplies power spectrum and sums the result:
  mel_spec[i, t] = sum(power_spec[:, t] * filter[i])
```

**Example output after mel-filterbank:**
```
mel_spec shape: (128, 430)
  - 128 frequency bins (mel-scale)
  - 430 time steps
  
mel_spec values: mostly in range [0.1, 10000] (power values)
```

---

## PHASE 3: PCEN TRANSFORMATION

### Step 3.1: Apply PCEN
**Code Location:** `baselines/deep_learning/Feature_extract.py` (line 112-114)
```python
pcen = librosa.core.pcen(mel_spec, sr=22050)
pcen = pcen.astype(np.float32)
return pcen
```

**What is PCEN?**
PCEN = Per-Channel Energy Normalization

It applies temporal smoothing and normalization to each mel-channel independently.

**Mathematical formula (simplified):**
```
pcen[i, t] = (S[i, t] / (M[i, t] + epsilon))^alpha - delta

Where:
  S[i, t]     = mel_spec[i, t] (input power)
  M[i, t]     = moving average of S[i, t] (temporal context)
  epsilon     = small constant to avoid division by zero
  alpha       = 0.98 (default compression factor)
  delta       = 2.0 (default bias)

M[i, t] = (1 - decay) * M[i, t-1] + decay * S[i, t]
  decay = 0.01 (default temporal decay rate)
```

**Intuition:**
```
For each frequency bin (mel-channel):
  1. Track the running average energy (moving average)
  2. Normalize current energy by this average
  3. Apply compression and bias
  4. Result: energy normalized relative to local context

Example for one frequency bin over time:
  
Time:      1    2    3    4    5    6    7
Power:   100  110  120  500  510  520  130
Moving:  100  105  112  240  300  350  260
PCEN:    -1.5 -1.2 -0.8  1.2  1.0  0.9 -0.8

Notice: PCEN responds to relative changes, not absolute values
        Constant 500-520 power gives low PCEN
        Because it's expected based on recent history
```

**Output:**
```
pcen shape: (128, 430) - same as mel_spec
pcen range: typically [-2 to 2] (normalized)
dtype: float32
```

**Why PCEN for Bioacoustics?**
```
Scenario: Bird call at 5000 Hz with wind noise background

Traditional log-mel-spectrogram:
  ├─ Captures: loud bird call, loud wind noise
  ├─ Problem: both appear equally loud
  └─ Model gets confused

PCEN:
  ├─ Tracks: baseline wind noise energy
  ├─ When bird call appears: sudden increase above baseline
  ├─ Result: bird call stands out as deviation
  └─ Model learns: "increases above local baseline = event"
  
PCEN is adaptive to changing background noise!
```

---

## PHASE 4: TRANSPOSE & TYPE CONVERSION

### Step 4.1: Transpose
**Code Location:** `baselines/deep_learning/Feature_extract.py` (line 121)
```python
return pcen.T  # Transpose!
```

**Why transpose?**
```
Before:  pcen.shape = (128, 430)
         └─ 128 frequency bins (rows)
         └─ 430 time steps (columns)
         └─ This is "frequency-first" format

After:   pcen.T.shape = (430, 128)
         └─ 430 time steps (rows)
         └─ 128 frequency bins (columns)
         └─ This is "time-first" format

Why time-first?
  - PyTorch conventions expect (sequence_length, features)
  - CNN input needs (batch, channels, height, width)
  - But here, sequential models expect time as first dimension
```

**Output:**
```
Shape: (430, 128)
  - 430 time steps
  - 128 mel-frequency features per timestep
```

### Step 4.2: Data Type Conversion
```python
pcen = pcen.astype(np.float32)
```

**Why float32?**
```
float64 (default):  8 bytes per value, 430 * 128 = 55,040 values
                    = 440 KB per audio (memory heavy)
float32:            4 bytes per value, same 440 KB becomes 220 KB
                    Still precise enough for audio features
                    GPU compatibility (most GPUs optimize for float32)
```

---

## PHASE 5: SEGMENTATION & STORAGE (Training Pipeline)

### Step 5.1: Convert Time to Frames
**Code Location:** `baselines/deep_learning/Feature_extract.py` (line 139-153)
```python
def time_2_frame(df, fps):
    '''Convert annotation times to frame indices'''
    # Add 25ms margin around onset/offset
    df.loc[:, 'Starttime'] = df['Starttime'] - 0.025
    df.loc[:, 'Endtime'] = df['Endtime'] + 0.025
    
    # Convert seconds to frame indices
    start_time = [int(np.floor(start * fps)) for start in df['Starttime']]
    end_time = [int(np.floor(end * fps)) for end in df['Endtime']]
    
    return start_time, end_time

# Example:
# fps = sr / hop_length = 22050 / 256 = 86.13 frames/second
# Annotation: "Bird call from 1.0 to 2.5 seconds"
# After margin: 0.975 to 2.525 seconds
# Convert to frames:
#   start = floor(0.975 * 86.13) = 84 frames
#   end = floor(2.525 * 86.13) = 217 frames
```

### Step 5.2: Segment Extraction (Long Annotations)
**Code Location:** `baselines/deep_learning/Feature_extract.py` (line 57-69)
```python
if end_ind - str_ind > seg_len:
    # Annotation is longer than segment length
    # Extract multiple overlapping segments
    
    shift = 0
    while end_ind - (str_ind + shift) > seg_len:
        # Extract segment from [str_ind+shift : str_ind+shift+seg_len]
        pcen_patch = pcen[int(str_ind + shift):int(str_ind + shift + seg_len)]
        
        # Store in HDF5 file
        hf['features'].resize((file_index + 1, pcen_patch.shape[0], pcen_patch.shape[1]))
        hf['features'][file_index] = pcen_patch
        label_list.append(label)
        file_index += 1
        shift = shift + hop_seg  # Move by hop_seg frames
```

**Visual example:**
```
Annotation: bird call from frame 84 to 400
seg_len = 17 frames, hop_seg = 10 frames

Extract segments:
  Segment 1: frames [84 : 101]      (17 frames)
  Segment 2: frames [94 : 111]      (17 frames, shifted by 10)
  Segment 3: frames [104 : 121]     (17 frames, shifted by 10)
  ...
  Segment N: frames [383 : 400]     (last segment)

Result:
  - Multiple training examples from single annotation
  - Each sample: (17, 128) = 17 time steps × 128 mel-bins
  - Same label for all segments
```

### Step 5.3: Segment Extraction (Short Annotations)
**Code Location:** `baselines/deep_learning/Feature_extract.py` (line 78-92)
```python
else:
    # Annotation is shorter than segment length
    # Tile/repeat to reach required length
    
    pcen_patch = pcen[str_ind:end_ind]
    repeat_num = int(seg_len / pcen_patch.shape[0]) + 1
    pcen_patch_new = np.tile(pcen_patch, (repeat_num, 1))
    pcen_patch_new = pcen_patch_new[0:int(seg_len)]
```

**Visual example:**
```
Annotation: bird call from frame 100 to 110 (only 10 frames)
seg_len = 17 frames (required)

Step 1: Extract segment
  pcen_patch = pcen[100:110]  # Shape: (10, 128)

Step 2: Calculate repeat count
  repeat_num = int(17 / 10) + 1 = 2
  
Step 3: Tile the segment
  [original] [original]
  Frames:  100-110, 100-110
  
Step 4: Trim to required length
  Take first 17 frames: frames 100-110, then 100-106
  Result shape: (17, 128)

Result:
  Segment = [bird_call_frames, bird_call_frames, partial_bird_call]
  └─ Artificially extended to match fixed length
  └─ Model learns from repeated pattern
```

---

## PHASE 6: NORMALIZATION (Z-score Standardization)

### Step 6.1: Compute Global Mean & Std
**Code Location:** `baselines/dcase2024_task5/src/datamodules/components/pcen.py` (line 42-54)
```python
def update_mean_std(self, feature_types=None):
    """Calculate global statistics across dataset"""
    if len(Feature_Extractor.mean_std.keys()) != 0:
        return  # Already computed, skip
    
    print("Calculating mean and std")
    for suffix in self.feature_types:  # e.g., "pcen"
        print(f"Calculating: {suffix}")
        features = []
        
        # Load pre-computed features from ~1000 audio files
        for audio_path in tqdm(self.files[:1000]):
            feature_path = audio_path.replace(".wav", f"_{suffix}.npy")
            features.append(np.load(feature_path).flatten())  # Flatten to 1D
        
        # Concatenate all features
        all_data = np.concatenate(features)  # Shape: (num_samples,)
        
        # Compute statistics
        Feature_Extractor.mean_std[suffix] = [
            np.mean(all_data),      # Global mean
            np.std(all_data)        # Global standard deviation
        ]
```

**Numerical example:**
```
Load 1000 audio files, each with PCEN shape (time_steps, 128)

File 1: (430, 128) → flatten → 55,040 values
File 2: (425, 128) → flatten → 54,400 values
...
File 1000: (440, 128) → flatten → 56,320 values

Concatenate: all_data with shape (~50 million values,)

Compute:
  mean = sum(all_data) / len(all_data) ≈ 1.4421
  std = sqrt(sum((all_data - mean)²) / len(all_data)) ≈ 1.2201
  
Store globally:
  Feature_Extractor.mean_std['pcen'] = [1.4421, 1.2201]
```

### Step 6.2: Apply Z-score Normalization
**Code Location:** `baselines/dcase2024_task5/src/datamodules/components/pcen.py` (line 57-68)
```python
def extract_feature(self, audio_path, feature_types=None, normalized=True):
    """Load and normalize features"""
    features = []
    for suffix in self.feature_types:
        feature_path = audio_path.replace(".wav", f"_{suffix}.npy")
        feat = np.load(feature_path)  # Load pre-computed features
        
        if normalized:
            mean, std = Feature_Extractor.mean_std[suffix]
            # Z-score normalization: (X - μ) / σ
            feat = (feat - mean) / std
        
        features.append(feat)
    
    # Concatenate features along frequency dimension
    return np.concatenate(features, axis=1)
```

**Formula:**
```
X_normalized = (X - μ) / σ

Where:
  X = original feature value
  μ = global mean (1.4421)
  σ = global standard deviation (1.2201)
  X_normalized = z-score (standardized value)
```

**Numerical example:**
```
Original PCEN value: 2.5
Global mean:        1.4421
Global std:         1.2201

X_normalized = (2.5 - 1.4421) / 1.2201
             = 1.0579 / 1.2201
             = 0.867

Original value:     -0.5
X_normalized = (-0.5 - 1.4421) / 1.2201
             = -1.9421 / 1.2201
             = -1.592

Result:
  ├─ Values centered around 0
  ├─ Std deviation ≈ 1
  ├─ Range typically [-3, 3]
  └─ More stable for neural network training
```

**Why normalization?**
```
Benefits:
  1. Neural networks train faster with zero-mean inputs
  2. Gradient flow is more stable
  3. Learning rate doesn't need adjustment for different ranges
  4. Prevents one feature from dominating others

Before normalization:
  Features in range [0, 5] → network learns slowly
  
After normalization:
  Features in range [-3, 3] → network converges quickly
```

---

## PHASE 7: BATCH CREATION FOR TRAINING

### Step 7.1: Episodic Batching
**Code Location:** `baselines/dcase2024_task5/src/datamodules/components/batch_sampler.py`

**Prototype Networks training strategy:**
```
Create episodic batches:
  - k_way = 5 (number of classes)
  - n_shot = 5 (support examples per class)
  - Query examples = same number
  
Batch composition:
  Support set:  5 classes × 5 examples = 25 samples
  Query set:    5 classes × 5 examples = 25 samples
  Total batch:  50 samples
  
Each sample shape: (17, 128)
  ├─ 17 time steps
  └─ 128 mel-frequency bins
  
Batch shape: (50, 17, 128)
```

**How batches are created:**
```python
# Episodic sampling:
for episode in range(n_episodes):
    batch = []
    classes = random_sample(all_classes, k=5)  # Select 5 random classes
    
    for cls in classes:
        # Get 10 examples from this class (5 support + 5 query)
        examples = random_sample(cls_examples, k=10)
        batch.extend(examples)
    
    # batch now has 50 examples (5 classes × 10 per class)
    yield batch
```

---

## COMPLETE FEATURE EXTRACTION FLOW (SUMMARY)

```
┌─────────────────────────────────────────────────────────────┐
│ 1. LOAD AUDIO
│    audio.wav (44100 Hz) → librosa.load() → (22050 Hz)
│    Output: y = (110250,) audio samples
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────────────────────────┐
│ 2. SCALE AUDIO
│    y = y * 2^32
│    Output: y = (110250,) with range [-2.1e9, 2.1e9]
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────────────────────────┐
│ 3. MEL-SPECTROGRAM
│    - Divide into frames (hop=256, n_fft=1024)
│    - FFT on each frame
│    - Apply 128 mel-scale filters
│    Output: mel_spec = (128, 430)
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────────────────────────┐
│ 4. PCEN TRANSFORMATION
│    - Temporal smoothing per channel
│    - Energy normalization
│    - Compression and bias
│    Output: pcen = (128, 430)
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────────────────────────┐
│ 5. TRANSPOSE & CONVERT
│    - Transpose to (430, 128)
│    - Convert to float32
│    Output: pcen.T = (430, 128)
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────────────────────────┐
│ 6. PARSE ANNOTATIONS
│    - Read CSV with onset/offset times
│    - Convert to frame indices (multiply by fps=86.13)
│    - Add 25ms margin
│    Output: start_frames, end_frames
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────────────────────────┐
│ 7. SEGMENT EXTRACTION
│    If annotation longer than 17 frames:
│      - Extract overlapping 17-frame segments (hop=10)
│    If annotation shorter than 17 frames:
│      - Tile/repeat to 17 frames
│    Output: Multiple segments of shape (17, 128)
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────────────────────────┐
│ 8. COMPUTE GLOBAL STATISTICS
│    - Load 1000 audio files
│    - Flatten all features
│    - Compute global mean & std
│    Output: mean=1.4421, std=1.2201
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────────────────────────┐
│ 9. NORMALIZATION (Z-SCORE)
│    feat = (feat - 1.4421) / 1.2201
│    Output: feat ∈ [-3, 3] typically
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────────────────────────┐
│ 10. BATCH CREATION
│     - Select 5 random classes
│     - Sample 10 examples from each class
│     - Create batch of 50 samples
│     Output: batch.shape = (50, 17, 128)
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────────────────────────┐
│ 11. NEURAL NETWORK INPUT
│     Reshape to (50, 1, 17, 128) for CNN
│     Feed through ResNet encoder
│     Output: embeddings (50, 512)
└─────────────────────────────────────────────────────────────┘
```

---

## KEY PARAMETERS REFERENCE

```yaml
Audio Processing:
  Sample Rate (sr):        22050 Hz
  FFT Window Size (n_fft): 1024 samples
  Hop Length:              256 samples
  
Time Resolution:
  Frame Duration:          1024 / 22050 ≈ 46.4 ms
  Hop Duration:            256 / 22050 ≈ 11.6 ms
  Frames Per Second:       22050 / 256 ≈ 86.13 fps
  
Mel-Spectrogram:
  Number of Mel-Bins:      128
  Max Frequency (fmax):    11025 Hz (= sr/2)
  Min Frequency (fmin):    50 Hz
  
Segmentation:
  Segment Length:          0.2 seconds
  Segment Length (frames): 17 frames
  Hop Segment:             0.1 seconds
  Hop Segment (frames):    10 frames
  
Normalization:
  Global Mean:             1.4421
  Global Std:              1.2201
  
Training:
  Classes Per Episode:     5 (k_way)
  Support Per Class:       5 (n_shot)
  Query Per Class:         5 (n_query)
  Batch Size:              50 samples
```

---

## DEBUGGING: WHAT TO CHECK

If features look wrong, check these steps:

```python
# Step 1: Audio loading
y, sr = librosa.load(path, sr=22050)
assert -1 <= y.min() <= y.max() <= 1  # Should be normalized
assert sr == 22050

# Step 2: Mel-spectrogram
mel = librosa.feature.melspectrogram(y, sr=22050, n_fft=1024, hop_length=256, n_mels=128)
assert mel.shape == (128, ~430)  # 128 mel-bins
assert mel.min() >= 0  # Should be non-negative (power)

# Step 3: PCEN
pcen = librosa.core.pcen(mel)
assert -2 <= pcen.min() <= pcen.max() <= 2  # Should be normalized
assert pcen.shape == mel.shape

# Step 4: Transpose
pcen_t = pcen.T
assert pcen_t.shape == (~430, 128)  # time × frequency

# Step 5: Segmentation
assert segment.shape == (17, 128)  # Fixed size

# Step 6: Normalization
assert -3 <= segment.min() <= segment.max() <= 3  # Z-score range
```

# DCASE Few-Shot Bioacoustic Code Analysis

## Project Overview
This project implements **few-shot learning for bioacoustic event detection** using prototype networks. The main goal is to detect and classify different animal/bird calls from audio files with minimal training examples.

---

## 1. MOST IMPORTANT CLASSES & KEY FILES

### **Data Processing Pipeline**
| Component | File | Purpose |
|-----------|------|---------|
| **Feature_Extractor** | [src/datamodules/components/pcen.py](baselines/dcase2024_task5/src/datamodules/components/pcen.py) | Extracts PCEN features from raw audio; calculates mean/std for normalization |
| **PrototypeDynamicArrayDataSet** | [src/datamodules/components/dynamic_pcen_dataset.py](baselines/dcase2024_task5/src/datamodules/components/dynamic_pcen_dataset.py) | Main training dataset that loads pre-computed PCEN features dynamically |
| **Datagen** | [src/datamodules/components/Datagenerator.py](baselines/dcase2024_task5/src/datamodules/components/Datagenerator.py) | Handles data loading, class balancing, train/val splitting, feature normalization |

### **Model Training**
| Component | File | Purpose |
|-----------|------|---------|
| **PrototypeModule** | [src/models/prototype_module.py](baselines/dcase2024_task5/src/models/prototype_module.py) | PyTorch Lightning module for training/validation/testing |
| **ResNet / SimpleDenseNet** | [src/models/components/simple_dense_net.py](baselines/dcase2024_task5/src/models/components/simple_dense_net.py) | Encoder network (feature extraction backbone) |
| **BasicBlock** | [baselines/deep_learning/Model.py](baselines/deep_learning/Model.py) | Residual blocks used in ResNet encoder |

### **Loss Functions & Metrics**
| Component | File | Purpose |
|-----------|------|---------|
| **prototypical_loss** | [src/utils/loss.py](baselines/dcase2024_task5/src/utils/loss.py) | Computes prototype loss for few-shot learning |
| **evaluation.py** | [src/utils/evaluation.py](baselines/dcase2024_task5/src/utils/evaluation.py) | Evaluation metrics for onset/offset prediction |

### **Batch Sampling**
| Component | File | Purpose |
|-----------|------|---------|
| **IdentityBatchSampler / EpisodicBatchSampler** | [src/datamodules/components/batch_sampler.py](baselines/dcase2024_task5/src/datamodules/components/batch_sampler.py) | Creates episodic batches for meta-learning |

---

## 2. AUDIO PREPROCESSING PIPELINE

### **Audio Input → PCEN Features Flow**

```
┌─────────────────────────────────────────────────────────────────┐
│                     WAV FILE LOADING                             │
│  librosa.load(audio_path, sr=22050)                             │
│  Output: time-series audio signal (sample_rate=22050 Hz)        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│              MEL-SPECTROGRAM COMPUTATION                         │
│  librosa.feature.melspectrogram(                                │
│    audio, sr=22050, n_fft=1024, hop_length=256,               │
│    n_mels=128, fmax=11025                                       │
│  )                                                               │
│  Output: (n_mels=128, time_steps) shaped array                 │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│              LOG MEL-SPECTROGRAM                                 │
│  log(mel_spec + eps) where eps=2.22e-16                         │
│  Converts energy to log scale (human perception)                │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│           PCEN (PER-CHANNEL ENERGY NORMALIZATION)               │
│  librosa.core.pcen(mel_spec, sr=22050)                         │
│  Applies temporal compression and normalization                 │
│  Output: (n_mels=128, time_steps) normalized features           │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│              TRANSPOSE & TYPE CONVERSION                         │
│  pcen.T  →  (time_steps, 128)                                   │
│  .astype(np.float32)                                             │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│         SEGMENTATION & FEATURE NORMALIZATION                    │
│  - Split into fixed-length segments                             │
│  - Normalize: (X - mean) / std                                   │
│  - mean=1.4421, std=1.2201 (pre-computed)                       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. DETAILED EXPLANATION: MEL-SPECTROGRAM & LOG-MEL-SPECTROGRAM

### **Step 1: Mel-Spectrogram Extraction**

**Function:** `librosa.feature.melspectrogram()`

**Parameters used:**
```python
sr = 22050         # Sample rate (Hz) - standard for speech/audio
n_fft = 1024       # FFT window size (frequency resolution)
hop_length = 256   # Hop/stride between frames (time resolution)
n_mels = 128       # Number of mel-frequency bins
fmax = 11025       # Maximum frequency (Hz) - Nyquist = 22050/2
```

**What it does:**
1. **Divides audio into overlapping frames** of 1024 samples with 256-sample hop
   - Frame duration: 1024/22050 ≈ 46.4 ms
   - Hop duration: 256/22050 ≈ 11.6 ms
   
2. **Computes FFT** for each frame → magnitude spectrum

3. **Applies Mel-scale filterbank** (128 filters) to map linear frequency to mel-scale
   - **Why Mel-scale?** Human ear perceives frequency logarithmically
   - Lower frequencies get more resolution, higher frequencies get less
   - Example: 100 Hz difference is more perceptually different than 10100-10200 Hz

4. **Output shape:** `(128 frequency bins, ~87 time steps)` for ~1 second of audio

### **Step 2: Log Conversion (Log-Mel-Spectrogram)**

```python
log_mel_spec = np.log(mel_spec + eps)  # eps=2.22e-16 (machine epsilon)
```

**Why logarithmic scale?**
- Human hearing perceives loudness logarithmically (not linearly)
- Compresses dynamic range (loud and quiet sounds both represented well)
- Improves model training by reducing outlier effects
- Typical values: dB scale [-40dB to 0dB] instead of [0 to 1000000]

### **Step 3: PCEN (Per-Channel Energy Normalization)**

```python
pcen = librosa.core.pcen(mel_spec, sr=22050)
```

**What PCEN does:**
- Applies **temporal smoothing** to each mel-channel independently
- Normalizes energy based on local temporal context
- More robust to loud background noise than log-mel
- Formula involves adaptive gain control per frequency bin
- **Output:** Similar shape to log-mel but with better noise robustness

**Key advantage:** PCEN is more robust than log-mel-spectrogram for noisy bioacoustic recordings where background noise varies over time.

---

## 4. FEATURE EXTRACTION CLASSES & METHODS

### **Feature_Extractor Class** 
**File:** [src/datamodules/components/pcen.py](baselines/dcase2024_task5/src/datamodules/components/pcen.py)

```python
class Feature_Extractor:
    """Extracts and normalizes audio features"""
    
    mean_std = {}  # Class variable storing normalization statistics
    
    def __init__(self, features, audio_path=[]):
        """
        Initialize with feature parameters
        Args:
            features: Config object with:
                - sr: 22050 (sample rate)
                - n_fft: 1024
                - hop_mel: 256
                - n_mels: 128
                - fmax: 11025
                - feature_types: "@"-separated suffix list (e.g., "pcen@mel")
            audio_path: List of directories to search for .wav files
        """
        self.sr = features.sr
        self.n_fft = features.n_fft
        self.hop = features.hop_mel
        self.n_mels = features.n_mels
        self.fmax = features.fmax
        self.feature_types = features.feature_types.split("@")
        
        # Recursively find all .wav files
        self.files = recursive_glob(audio_path, ".wav")
        
        # Compute mean/std for each feature type across ~1000 files
        self.update_mean_std()
    
    def update_mean_std(self):
        """
        Compute global mean/std for each feature type
        Used for feature normalization across entire dataset
        
        Process:
        1. For each feature type (e.g., "pcen", "mel"):
        2. Load pre-computed .npy files (e.g., audio_001_pcen.npy)
        3. Concatenate all features
        4. Store: Feature_Extractor.mean_std[type] = [mean, std]
        """
        for suffix in self.feature_types:
            features = []
            # Load ~1000 pre-computed feature files
            for audio_path in self.files[:1000]:
                feature_path = audio_path.replace(".wav", f"_{suffix}.npy")
                features.append(np.load(feature_path).flatten())
            
            all_data = np.concatenate(features)
            Feature_Extractor.mean_std[suffix] = [np.mean(all_data), np.std(all_data)]
    
    def extract_feature(self, audio_path, feature_types=None, normalized=True):
        """
        Extract and normalize features for a single audio file
        
        Args:
            audio_path: Path to .wav file
            feature_types: Which types to extract
            normalized: Apply z-score normalization?
        
        Returns:
            Array of shape (time_steps, n_feature_dims)
            where n_feature_dims = sum of all feature channel counts
        """
        features = []
        for suffix in (feature_types or self.feature_types):
            # Load pre-computed feature
            feature_path = audio_path.replace(".wav", f"_{suffix}.npy")
            feat = np.load(feature_path)
            
            if normalized:
                mean, std = Feature_Extractor.mean_std[suffix]
                feat = (feat - mean) / std  # Z-score normalization
            
            features.append(feat)
        
        # Concatenate across frequency dimension
        return np.concatenate(features, axis=1)
```

---

## 5. DATASET CLASSES & DYNAMIC FEATURE LOADING

### **PrototypeDynamicArrayDataSet Class**
**File:** [src/datamodules/components/dynamic_pcen_dataset.py](baselines/dcase2024_task5/src/datamodules/components/dynamic_pcen_dataset.py)

**Purpose:** Loads PCEN features dynamically during training (on-the-fly)

```python
class PrototypeDynamicArrayDataSet(Dataset):
    """
    Dynamically loads PCEN features from .npy files
    Performs random segmentation for data augmentation
    """
    
    def __init__(self, path, features, train_param):
        self.path = path
        self.features = features
        self.train_param = train_param
        
        # Initialize feature extractor
        self.fe = Feature_Extractor(
            features, 
            audio_path=[path.train_dir, path.eval_dir]
        )
        
        # Metadata dictionary structure:
        # meta[class_name] = {
        #     "info": [(start_sec, end_sec), ...],  # Positive segments
        #     "neg_info": [(start_sec, end_sec), ...],  # Negative segments
        #     "file": [audio_path1, audio_path2, ...],
        #     "duration": [duration1, duration2, ...]
        # }
        self.meta = {}
        self.pcen = {}  # Cache of loaded PCEN features
        
        # Parse CSV annotations and build metadata
        self.build_meta()
        self.classes = list(self.meta.keys())
    
    def __getitem__(self, idx):
        """
        Return a training example for episodic training
        
        Returns:
            - segment: PCEN features of shape (seg_len=17, n_mels=128)
            - class_idx: Integer class label
            - class_name: String class name
        """
        class_name = self.classes[idx]
        
        # Randomly select a positive example from this class
        segment = self.select_positive(class_name)
        
        # If using negative contrast learning
        if self.train_param.negative_train_contrast:
            segment_neg = self.select_negative(class_name)
            return (
                segment.astype(np.float32),
                segment_neg.astype(np.float32),
                self.classes2int[class_name] * 2,      # Positive class label
                self.classes2int[class_name] * 2 + 1,  # Negative class label
            )
        
        return segment.astype(np.float32), self.classes2int[class_name], class_name
    
    def select_positive(self, class_name):
        """
        Randomly select a positive example from annotated segments
        1. Pick random segment from class's positive annotations
        2. Extract sub-segment of fixed length
        3. Tile if too short
        """
        segment_idx = np.random.randint(len(self.meta[class_name]["info"]))
        start, end = self.meta[class_name]["info"][segment_idx]
        
        segment = self.select_segment(
            start, end,
            self.pcen[self.meta[class_name]["file"][segment_idx]],
            seg_len=int(self.seg_len * self.fps)
        )
        return segment
    
    def select_segment(self, start, end, pcen, seg_len=17):
        """
        Extract fixed-length segment from PCEN features
        
        Args:
            start, end: Time boundaries in seconds
            pcen: Pre-loaded PCEN array (time_steps, 128)
            seg_len: Target segment length in frames
        
        Process:
        1. Convert time to frame indices
        2. If segment too short: tile (repeat) the segment
        3. If segment too long: random crop
        """
        start_frame = int(start * self.fps)
        end_frame = int(end * self.fps)
        duration_frames = end_frame - start_frame
        
        if duration_frames < seg_len:
            # Segment too short → tile/repeat until reaching seg_len
            x = pcen[start_frame:end_frame]
            tile_times = np.ceil(seg_len / duration_frames)
            x = np.tile(x, (int(tile_times), 1))
            x = x[:seg_len]  # Trim to exact size
        else:
            # Segment long enough → random crop
            rand_start = np.random.uniform(start_frame, end_frame - seg_len)
            x = pcen[int(rand_start):int(rand_start) + seg_len]
        
        return x
    
    def build_meta(self):
        """
        Parse all CSV annotation files and build metadata dictionary
        1. For each .csv file (contains onset/offset annotations)
        2. Extract class name and audio file path
        3. Build metadata with positive and negative segments
        """
        for csv_file in self.all_csv_files:
            glob_cls_name = self.get_glob_cls_name(csv_file)
            df_pos = self.get_df_pos(csv_file)  # Get positive rows
            start_time, end_time = self.get_time(df_pos)  # Parse onset/offset
            cls_list = self.get_cls_list(df_pos, glob_cls_name, start_time)
            
            # Update meta with these annotations
            self.update_meta(start_time, end_time, cls_list, csv_file)
```

---

## 6. FEATURE PARAMETERS FROM CONFIG

**File:** [configs/train.yaml](baselines/dcase2024_task5/configs/train.yaml) & [deep_learning/config.yaml](baselines/deep_learning/config.yaml)

```yaml
features:
  seg_len: 0.200          # Segment length in seconds (200ms)
  hop_seg: 0.100          # Hop between segments (100ms) - 50% overlap
  sr: 22050               # Sample rate (Hz)
  n_fft: 1024             # FFT size for STFT
  hop_mel: 256            # Hop length for mel-spectrogram
  n_mels: 128             # Number of mel-frequency bins
  fmax: 11025             # Maximum frequency (Hz) - Nyquist = sr/2
  fmin: 50                # Minimum frequency (Hz)

# Computed values:
# Time resolution (fps = frames per second)
#   fps = sr / hop_mel = 22050 / 256 ≈ 86.13 fps
# 
# Segment length in frames:
#   seg_len_frames = 0.200 * 86.13 ≈ 17 frames
#
# Therefore: each training example = (17 time steps, 128 mel bins)
```

---

## 7. TRAINING PIPELINE ARCHITECTURE

### **Data Flow During Training:**

```
┌─────────────────────────────────────────────────────────────────┐
│  PrototypeDataModule (PyTorch Lightning)                        │
│  - Loads PrototypeDynamicArrayDataSet                           │
│  - Uses IdentityBatchSampler for episodic batching              │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│  Episodic Batch [B, 17, 128]                                    │
│  - B = k_way * n_shot * 2 = 5 * 5 * 2 = 50                     │
│  - 5 classes (k_way), 5 support + 5 query per class            │
│  - 17 time steps, 128 mel-bins per sample                       │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│  Encoder Network (ResNet / SimpleDenseNet)                      │
│  - Input: [50, 17, 128]                                         │
│  - Reshape to: [50, 1, 17, 128] (add channel dim for CNN)       │
│  - Process through conv blocks                                  │
│  - Output: [50, embedding_dim]                                  │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│  Prototypical Loss Computation                                  │
│  1. Compute prototypes (mean embedding per class)               │
│  2. Compute distances from query to prototypes                  │
│  3. Classify query examples                                     │
│  4. Compute loss and accuracy                                   │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│  Backward Pass & Optimization                                   │
│  - Update encoder weights                                       │
│  - Learning rate: 0.0001 with exponential decay (γ=0.5)         │
└─────────────────────────────────────────────────────────────────┘
```

---

## 8. MODEL ENCODER ARCHITECTURE

### **ResNet for Audio Features**
**File:** [baselines/deep_learning/Model.py](baselines/deep_learning/Model.py)

```python
class ResNet(nn.Module):
    """
    4-layer ResNet adapted for audio spectrograms
    Input: (batch, 1, time_steps, n_mels) = (B, 1, 17, 128)
    """
    
    def __init__(self, drop_rate=0.1):
        # 4 residual blocks with progressively larger channels
        self.layer1 = self._make_layer(BasicBlock, 64, stride=2)   # (B, 64, 8, 64)
        self.layer2 = self._make_layer(BasicBlock, 128, stride=2)  # (B, 128, 4, 32)
        self.layer3 = self._make_layer(BasicBlock, 64, stride=2)   # (B, 64, 2, 16)
        # layer4 is optional/not used
        
        self.pool = nn.AdaptiveAvgPool2d((4, 2))  # (B, 64, 4, 2) = 512 dims
    
    def forward(self, x):
        # x: (B, 17, 128)
        x = x.view(-1, 1, 17, 128)  # Add channel dimension
        
        x = self.layer1(x)  # Stride=2, spatial dims reduced
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)    # Global average pooling
        
        x = x.view(x.size(0), -1)  # Flatten: (B, 512)
        return x  # Return embedding vector
```

### **BasicBlock (Residual Block)**
```python
class BasicBlock(nn.Module):
    """
    Standard residual block with:
    - 3x3 convolutions
    - Batch normalization
    - Leaky ReLU activation
    - Skip connection
    - Max pooling
    """
    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out += residual  # Skip connection
        out = self.relu(out)
        out = self.maxpool(out)
        
        return out
```

---

## 9. PROTOTYPICAL LOSS FUNCTION

**File:** [src/utils/loss.py](baselines/dcase2024_task5/src/utils/loss.py)

The loss function is central to few-shot learning:

```python
def prototypical_loss(x_out, y, n_shot):
    """
    Prototypical Networks loss
    
    Args:
        x_out: Embeddings from encoder, shape [B, embedding_dim]
        y: Labels, shape [B]
        n_shot: Number of support examples per class (5)
    
    Process:
    1. Split batch into support (first n_shot * k_way samples)
       and query (remaining samples)
    2. Compute prototype = mean embedding per class from support set
    3. Compute distance matrix: query_embedding × class_prototypes
    4. Cross-entropy loss on distances
    5. Compute accuracy: classification correctness
    
    Output:
        loss: Scalar loss value
        acc: Classification accuracy
        supcon: Supplementary contrastive loss
    """
```

---

## 10. SUMMARY OF PREPROCESSING STEPS

### **From WAV to Training Input:**

1. **Load WAV file** → `librosa.load(path, sr=22050)` → audio signal
2. **Compute Mel-spectrogram** → 128 mel-frequency bins, ~86 fps frame rate
3. **Log scale conversion** → `log(mel_spec + eps)` → dynamic range compression
4. **Apply PCEN** → `librosa.core.pcen()` → noise-robust normalization
5. **Transpose** → Shape becomes `(time_steps, 128)` instead of `(128, time_steps)`
6. **Segment** → Extract `17 frame × 128 bin` patches from annotated regions
7. **Normalize** → Z-score: `(X - mean) / std` using dataset statistics
8. **Convert dtype** → `np.float32` for PyTorch compatibility
9. **Batch in episodes** → Group into episodic batches for meta-learning
10. **Feed to encoder** → ResNet processes and produces embeddings

### **Key Hyperparameters:**

| Parameter | Value | Meaning |
|-----------|-------|---------|
| sr | 22050 Hz | Sample rate |
| n_fft | 1024 | FFT window size |
| hop_mel | 256 | Hop size for spectrogram (11.6ms) |
| n_mels | 128 | Frequency bins |
| seg_len | 0.2 s | 17 frames × 11.6 ms |
| fps | 86.13 | Frames per second (sr/hop_mel) |
| n_shot | 5 | Support examples per class |
| k_way | 5 | Number of classes per episode |

---

## 11. KEY DIFFERENCES: PCEN vs LOG-MEL

| Aspect | Log-Mel-Spectrogram | PCEN |
|--------|-------------------|------|
| **Formula** | log(mel_spec) | Normalized log-mel with temporal smoothing |
| **Noise Robustness** | Moderate | High (temporal adaptation) |
| **Computation** | O(1) per frame | O(1) with state (temporal context) |
| **Use Case** | Speech, music | Bioacoustics, noisy environments |
| **Why used here** | Perceptual relevance | Better for bird/animal sounds with varying background |

---

## 12. ENTRY POINTS

### **Training:**
```bash
# Main entry point
python baselines/dcase2024_task5/train.py
# Uses: PrototypeDataModule → PrototypeDynamicArrayDataSet → PrototypeModule
```

### **Feature Extraction:**
```bash
# Older baseline using pre-computed h5 files
python baselines/deep_learning/main.py
# Uses: Feature_Extractor + h5py for storage
```

### **Testing/Inference:**
```bash
# Validation during training is integrated in PrototypeModule.test_step()
# Onset-offset detection implemented in test_step() method
```

---

## CONCLUSION

This codebase implements a **sophisticated few-shot learning system for bioacoustic detection**:

- **Preprocessing**: WAV → PCEN features (noise-robust, perceptually-motivated)
- **Data Loading**: Dynamic on-the-fly segmentation with class balancing
- **Model**: ResNet encoder + prototypical loss (metric learning)
- **Training**: Episodic meta-learning with support/query split
- **Output**: Embeddings that enable few-shot classification with minimal examples

The use of **PCEN** over standard log-mel-spectrogram is a key design choice for handling **real-world bioacoustic recordings** where background noise varies significantly.
