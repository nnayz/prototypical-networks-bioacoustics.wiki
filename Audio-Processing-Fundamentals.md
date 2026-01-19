# Audio Processing Fundamentals

This page explains fundamental audio processing concepts for those new to the domain. Understanding these concepts is essential for working with bioacoustic event detection.

## Raw Audio: The Starting Point

Audio is a continuous waveform - amplitude values over time, sampled at a fixed rate.

```
Raw Audio Waveform (sampled at 22050 Hz = 22050 samples per second):

amplitude
    |    /\      /\/\           /\
    |   /  \    /    \    /\   /  \
  0 |--/----\--/------\--/--\-/----\------
    | /      \/        \/    \/      \
    |/                              \/
    +--------------------------------------> time

    1 second = 22050 individual amplitude samples
```

**Key Parameter**: `sr` (sample rate) = 22050 Hz in our project

## The Problem with Raw Audio

Raw waveforms are difficult for neural networks to process:
- Very long sequences (22050 samples per second)
- Hard to capture frequency information
- Sensitive to phase shifts

**Solution**: Convert to **spectrograms** - 2D time-frequency representations.

## What is a Frame?

To create a spectrogram, we:
1. Take a small **window** of audio samples
2. Apply FFT (Fast Fourier Transform) to get frequency content
3. This becomes ONE **frame**
4. Slide the window forward and repeat

```
Raw audio: [sample_0, sample_1, sample_2, ... sample_22049] (1 second)

           +----------+
Window 1:  |  1024    |                                    -> Frame 1
           +----------+
                +----------+
Window 2:       |  1024    |                               -> Frame 2
                +----------+
                     +----------+
Window 3:            |  1024    |                          -> Frame 3
                     +----------+
                          ...
```

**A FRAME = the frequency content of one small window of audio**

Each frame contains `n_mels` values (128 in our project), representing energy in different frequency bands.

## Hop Length: The Step Size

**Hop length** = how many samples we move forward between windows.

```
n_fft = 1024 (window size in samples)
hop_length = 256 (how far to move between windows)

Sample indices:
Window 1: samples [0    - 1023]     -> Frame 1
Window 2: samples [256  - 1279]     -> Frame 2  (moved 256 forward)
Window 3: samples [512  - 1535]     -> Frame 3  (moved 256 forward)
Window 4: samples [768  - 1791]     -> Frame 4
...

Notice: Windows OVERLAP by 768 samples (1024 - 256)
```

**Why overlap?** To capture smooth transitions. Without overlap, events at window boundaries might be missed.

## Frames Per Second (FPS)

```python
fps = sr / hop_length
fps = 22050 / 256 = 86.13 frames per second
```

| Audio Duration | Number of Frames |
|---------------|------------------|
| 1 second | ~86 frames |
| 10 seconds | ~860 frames |
| 60 seconds | ~5160 frames |

**Spectrogram shape**: `(num_frames, n_mels)` = `(5160, 128)` for 60s audio

## Converting Time to Frames

```python
def time_to_frame(time_seconds, fps=86):
    return int(time_seconds * fps)

# Example: Event from 0.5s to 0.8s
start_time = 0.5  # seconds
end_time = 0.8    # seconds

start_frame = int(0.5 * 86) = 43
end_frame = int(0.8 * 86) = 69

# This event spans frames 43 to 69 (26 frames = 0.3 seconds)
```

## Segment Length (seg_len)

**seg_len** = the number of frames we extract as one "patch" for the model.

The model expects fixed-size inputs. But bird calls have different durations:
- Short call: 0.1s = 9 frames
- Long call: 0.5s = 43 frames

**Training**: Fixed `seg_len = 17 frames` (~0.2 seconds)

**Evaluation**: Adaptive `seg_len` based on support shot durations

### Handling Different Lengths

**If event is shorter than seg_len:**
```python
# Event: 9 frames, seg_len: 17 frames
# Solution: TILE (repeat) the segment

event = [f1, f2, f3, f4, f5, f6, f7, f8, f9]  # 9 frames
tiled = [f1, f2, ..., f9, f1, f2, ..., f9, ...]  # repeated
segment = tiled[:17]  # take first 17 frames
```

**If event is longer than seg_len:**
```python
# Event: 50 frames, seg_len: 17 frames
# Solution: Extract MULTIPLE overlapping patches

Patch 1: frames [0:17]
Patch 2: frames [6:23]   (hop forward by hop_seg)
Patch 3: frames [12:29]
...
Last patch: frames [33:50]
```

## Hop Segment (hop_seg)

**hop_seg** = how many frames to move between overlapping patches.

```
seg_len = 26 frames
hop_seg = 6 frames (typically seg_len // 4)

Sliding window over query audio:
[==========================]                    Window 1 (frames 0-26)
      [==========================]              Window 2 (frames 6-32)
            [==========================]        Window 3 (frames 12-38)
                  [==========================]  Window 4 (frames 18-44)
                        ...

Each window overlaps with the previous by (26 - 6) = 20 frames
```

## Padding

**Padding** = adding extra time before/after event boundaries.

```python
# padding = 25 milliseconds = 0.025 seconds

# Original annotation: 0.5s to 0.8s
# With padding: (0.5 - 0.025)s to (0.8 + 0.025)s = 0.475s to 0.825s
```

**Why padding?**

1. **Annotation imprecision**: Human annotators might not mark exact boundaries
2. **Attack/decay**: Bird calls have onset and fade-out that might be outside the marked region
3. **Context**: A bit of surrounding audio helps the model

```
Without padding:
                    |------CALL------|
Annotation:         ^                ^
                  0.5s             0.8s
Extracted:          [================]  <- might cut off start/end

With padding (25ms):
                  |--------CALL--------|
Padded region:    ^                    ^
                0.475s              0.825s
Extracted:        [====================]  <- captures full call + context
```

**Note**: For negative segments, `padding=0.0` is used to maximize the available negative region.

## Summary Table

| Term | What it is | Value in Project | Unit |
|------|-----------|-----------------|------|
| **Sample** | Single amplitude value | - | - |
| **sr** | Sampling rate | 22050 | Hz |
| **n_fft** | FFT window size | 1024 | samples |
| **hop_length** (hop_mel) | Samples between windows | 256 | samples |
| **Frame** | Frequency content of one window | 128 values | mel bins |
| **fps** | Frames per second | ~86 | frames/sec |
| **n_mels** | Number of mel frequency bins | 128 | bins |
| **seg_len** | Segment size for model | 17 (train) | frames |
| **hop_seg** | Frames between segments | seg_len//4 | frames |
| **padding** | Extra time at boundaries | 0.025 | seconds |

## Visual Summary

```
RAW AUDIO (22050 samples/sec)
|
v
+------------------+
| FFT Windows      |  n_fft=1024, hop=256
| (overlapping)    |
+------------------+
|
v
SPECTROGRAM (86 frames/sec, 128 mel bins)
|
v
+------------------+
| Segment          |  seg_len=17 frames (~0.2s)
| Extraction       |  hop_seg=4 frames
+------------------+
|
v
MODEL INPUT (17, 128)
```

## Related Pages

- **[Feature Extraction](Feature-Extraction)** - PCEN and Logmel features
- **[Data Loading](Data-Loading)** - How segments are loaded
- **[Evaluation Flow](Evaluation-Flow)** - How inference uses these concepts
- **[Configuration](Configuration)** - All parameters

---

*Understanding frames, hop lengths, and segments is fundamental to working with audio spectrograms. These concepts appear throughout the training and evaluation pipeline.*
