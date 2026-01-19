# Evaluation Flow

This page provides a detailed, step-by-step explanation of how models are evaluated on the DCASE few-shot bioacoustic event detection task.

## The Evaluation Task

**Goal**: Given a long audio file and 5 example clips of a bird call, find ALL occurrences of that bird call in the audio.

```
INPUT:
  - Audio file: 60+ seconds of continuous recording
  - CSV file: First 5 POS annotations = your "examples" (support shots)

OUTPUT:
  - List of (start_time, end_time) for every detected bird call

GROUND TRUTH:
  - Remaining POS annotations (after the first 5) in the CSV file
```

## Step 1: Load Evaluation Dataset

**File**: [test_loader_ada_seglen_better_neg_v2.py](../preprocessing/sequence_data/test_loader_ada_seglen_better_neg_v2.py)

For each audio file in the validation set:

```
Validation_Set/
+-- ME/                          # Folder 1
|   +-- audio1.wav               # 60 seconds of recording
|   +-- audio1.csv               # Annotations
|   +-- audio2.wav
|   +-- audio2.csv
+-- PB/                          # Folder 2
|   +-- ...
+-- PB24/                        # Folder 3
    +-- ...
```

**CSV Annotation Example** (audio1.csv):
```csv
Starttime,Endtime,Q_BirdSpeciesA
0.5,0.8,POS       <- Support shot 1 (GIVEN to model)
1.2,1.6,POS       <- Support shot 2 (GIVEN to model)
2.0,2.3,POS       <- Support shot 3 (GIVEN to model)
2.8,3.2,POS       <- Support shot 4 (GIVEN to model)
3.5,3.9,POS       <- Support shot 5 (GIVEN to model)
-------------------------------------------------
5.0,5.4,POS       <- QUERY region - model must find this
7.2,7.8,POS       <- QUERY region - model must find this
10.0,10.5,UNK     <- Unknown (don't penalize if detected)
12.3,12.9,POS     <- QUERY region - model must find this
...
```

## Step 2: Prepare Support Sets (X_pos, X_neg)

### Positive Support (X_pos)

Extract the first 5 POS events as support examples:

```python
# Get indices of first 5 POS events
index_sup = np.where(Q_list == "POS")[0][:n_shot]  # [0, 1, 2, 3, 4]

# Convert time to frames (with 25ms padding)
start_time, end_time = time_2_frame(df, fps=86, padding=0.025)

# Extract PCEN features for each support shot
for index in index_sup:
    segment = pcen[start_time[index]:end_time[index]]
    # Tile or split to match seg_len
    feat_pos.append(segment)
```

**Result**: `X_pos` shape = `(num_pos_patches, seg_len, 128)`

### Negative Support (X_neg)

Negatives come from gaps between the 5 support POS events (or from CSV NEG annotations):

```
Timeline of first 5 POS events:

    |--POS1--|     |--POS2--|     |--POS3--|     |--POS4--|     |--POS5--|
    0.5    0.8     1.2    1.6     2.0    2.3     2.8    3.2     3.5    3.9

Gap-based negative regions:
         ^^^^          ^^^^          ^^^^          ^^^^
         NEG1          NEG2          NEG3          NEG4
       (0.8-1.2)     (1.6-2.0)     (2.3-2.8)     (3.2-3.5)
```

**Result**: `X_neg` shape = `(num_neg_patches, seg_len, 128)`

### Adaptive Segment Length

Unlike training (fixed `seg_len=17`), evaluation uses **adaptive** segment length:

```python
# Find max duration among 5 support shots
durations = [end_time[i] - start_time[i] for i in index_sup]
max_len = max(durations)

# Set seg_len based on max_len
if max_len < 8:
    seg_len = 8
elif max_len < 200:
    seg_len = max_len
elif max_len < 400:
    seg_len = max_len // 2
else:
    seg_len = max_len // 4

hop_seg = seg_len // 4  # Typically 25% hop
```

## Step 3: Prepare Query Set (X_query)

The query is **everything AFTER the 5th support shot** - the model must scan this entire region.

```
Full audio spectrogram:
+--------------------------------------------------------------------------+
| ==== ==== ==== ==== ==== ................................................|
| POS1 POS2 POS3 POS4 POS5 |<- QUERY REGION (everything after POS5)       |
|                          |                                               |
|                    strt_indx_query (frame where POS5 ends)               |
+--------------------------------------------------------------------------+
```

**Sliding window over query region**:

```python
strt_indx_query = end_time[index_sup[-1]]  # End of 5th POS event
end_idx = pcen.shape[0] - 1                # End of audio

# Slide window of seg_len with hop_seg
hop_query = 0
while end_idx - (strt_indx_query + hop_query) > seg_len:
    patch = pcen[strt_indx_query + hop_query : strt_indx_query + hop_query + seg_len]
    feat_query.append(patch)
    hop_query += hop_seg

# Example: 60s audio, query starts at frame 336
# With seg_len=26, hop_seg=6
# Total windows: ~804 windows
```

**Result**: `X_query` shape = `(num_windows, seg_len, 128)`

## Step 4: Compute Prototypes

### Positive Prototype

```python
# Encode all positive support patches
pos_embeddings = []
for patch in X_pos:
    emb = encoder(patch)  # -> (1, 2048)
    pos_embeddings.append(emb)

# Average to get prototype
pos_proto = torch.stack(pos_embeddings).mean(dim=0)  # -> (2048,)
```

### Negative Prototype (with iterations)

To reduce noise, we run **3 iterations** with different negative samples:

```python
iterations = 3
samples_neg = 150  # Sample 150 negatives each time

prob_comb = []
for iter in range(iterations):
    # Randomly sample 150 negatives
    neg_indices = torch.randperm(len(X_neg))[:samples_neg]
    X_neg_sampled = X_neg[neg_indices]

    # Encode and average -> negative prototype
    neg_embeddings = encoder(X_neg_sampled)  # (150, 2048)
    neg_proto = neg_embeddings.mean(dim=0)   # (2048,)

    # Classify all query windows with this neg_proto
    probs = classify_queries(X_query, pos_proto, neg_proto)
    prob_comb.append(probs)

# Average probabilities across iterations
prob_final = np.mean(prob_comb, axis=0)  # (num_windows,)
```

## Step 5: Classify Query Windows

For each query window, compute probability of being positive:

```python
def classify_query(query_emb, pos_proto, neg_proto):
    # Compute distances
    dist_pos = euclidean_distance(query_emb, pos_proto)
    dist_neg = euclidean_distance(query_emb, neg_proto)

    # Softmax over negative distances
    dists = torch.stack([dist_pos, dist_neg])
    probs = F.softmax(-dists, dim=0)

    # Return probability of positive class
    return probs[0].item()
```

**Visual**:
```
                    Embedding Space

           [neg_proto]o

                       \ d_neg=4.2
                        \
                    query o--------------o[pos_proto]
                              d_pos=1.8

    distances = [1.8, 4.2]
    softmax(-distances) = [0.92, 0.08]

    prob_positive = 0.92  <- HIGH (query is close to positive)
```

**Result**: `prob_final` = array of probabilities for each window, e.g., `[0.12, 0.15, 0.89, 0.92, 0.94, ...]`

## Step 6: Threshold and Extract Events

### Try Multiple Thresholds

```python
thresh_list = np.arange(0, 1, 0.05)  # [0.0, 0.05, 0.10, ..., 0.95]

for thresh in thresh_list:
    # Binarize probabilities
    prob_thresh = np.where(prob_final > thresh, 1, 0)
    # Example: [0.12, 0.89, 0.92, 0.21] with thresh=0.5 -> [0, 1, 1, 0]
```

### Edge Detection (Onset/Offset)

```python
# Use convolution to find edges
krn = np.array([1, -1])
changes = np.convolve(krn, prob_thresh)

# prob_thresh: [0, 0, 1, 1, 1, 1, 0, 0]
# After conv:  [0, 0, 1, 0, 0, 0,-1, 0, 0]
#                    ^ onset    ^ offset
#              (0->1 transition) (1->0 transition)

onset_frames = np.where(changes == 1)[0]   # [2]
offset_frames = np.where(changes == -1)[0] # [6]
```

### Convert to Timestamps

```python
# Convert frame indices to actual seconds
str_time_query = strt_index_query * hop_mel / sr  # Query start time

onset_seconds = onset_frames * hop_seg * hop_mel / sr + str_time_query
offset_seconds = offset_frames * hop_seg * hop_mel / sr + str_time_query

# Example: onset_frame=2, hop_seg=6, hop_mel=256, sr=22050, query_start=3.9s
# onset_time = 2 * 6 * 256 / 22050 + 3.9 = 4.04 seconds
```

## Step 7: Post-Processing

Two types of post-processing are applied:

### Adaptive Duration Filter

Remove predictions shorter than `threshold * min_support_duration`:

```python
# For each audio, find min duration of 5 support shots
min_duration = min([e.end - e.start for e in support_shots])

# Filter: keep if duration >= threshold * min_duration
# threshold values: 0.2, 0.3, 0.4, 0.5

# Example: min_duration = 0.3s, threshold = 0.5
# min_allowed = 0.15s
# Prediction of 0.08s -> REMOVED (too short)
# Prediction of 0.20s -> KEPT
```

### Fixed Duration Filter

Remove predictions shorter than a fixed threshold:

```python
# threshold_length values: 0.05, 0.10, 0.15, 0.20 seconds

# Example: threshold_length = 0.15s
# Prediction of 0.08s -> REMOVED
# Prediction of 0.20s -> KEPT
```

## Step 8: DCASE Evaluation

### Match Predictions to Ground Truth

```python
MIN_IOU_TH = 0.3  # Minimum 30% overlap for a match

# Remove first 5 support shots from ground truth
ref_df = remove_shots_from_ref(ground_truth, n_shots=5)

# Match using IoU (Intersection over Union)
matches = match_events(predictions, ground_truth, min_iou=0.3)
```

**IoU Calculation**:
```
Ground Truth:     |-------|        (5.0s to 5.4s)
Prediction:           |-------|    (5.2s to 5.6s)

Intersection:         |----|       (5.2s to 5.4s) = 0.2s
Union:            |---------|      (5.0s to 5.6s) = 0.6s

IoU = 0.2 / 0.6 = 0.33 >= 0.3 -> MATCH!
```

### Count TP, FP, FN

```python
TP = len(matches)                           # Correctly detected
FP = len(predictions) - TP - matches_UNK    # Wrong detections
FN = len(ground_truth_POS) - TP             # Missed events
```

### Compute F-Measure

```python
precision = TP / (TP + FP)
recall = TP / (TP + FN)
fmeasure = TP / (TP + 0.5 * (FP + FN))  # Equivalent to F1
```

### Aggregate Across Folders

Scores are computed per folder (ME, PB, PB24), then combined using **harmonic mean**:

```python
overall_fmeasure = harmonic_mean([
    scores_ME["fmeasure"],
    scores_PB["fmeasure"],
    scores_PB24["fmeasure"]
])

# Harmonic mean penalizes large differences
# If ME=80%, PB=10%, PB24=10%:
#   Arithmetic mean = 33.3%
#   Harmonic mean = 18.5%  <- More conservative
```

## Step 9: Select Best Configuration

The validation evaluates **180 configurations**:
- 20 probability thresholds (0.0 to 0.95)
- 9 post-processing settings (1 raw + 4 adaptive + 4 fixed)

```python
best = None
for threshold in [0.0, 0.05, ..., 0.95]:
    for post_proc in [None, "adaptive_0.2", ..., "fixed_0.20"]:
        scores = evaluate(predictions_with_this_config)
        if scores["fmeasure"] > best["fmeasure"]:
            best = scores

# Log the BEST f-measure
self.log("val/fmeasure", best["fmeasure"])
```

## Complete Flow Diagram

```
+-----------------------------------------------------------------------------+
|                        EVALUATION FLOW SUMMARY                              |
+-----------------------------------------------------------------------------+

For EACH audio file in validation set:
+-----------------------------------------------------------------------------+
| 1. LOAD DATA                                                                |
|    +- audio.wav -> PCEN spectrogram (5160, 128)                             |
|    +- audio.csv -> annotations                                              |
|                                                                             |
| 2. PREPARE SUPPORT SETS                                                     |
|    +- X_pos: First 5 POS events -> (num_patches, seg_len, 128)              |
|    +- X_neg: Gaps between support events -> (num_patches, seg_len, 128)     |
|                                                                             |
| 3. PREPARE QUERY SET                                                        |
|    +- X_query: Sliding window over remaining audio -> (~800, seg_len, 128)  |
|                                                                             |
| 4. COMPUTE PROTOTYPES                                                       |
|    +- pos_proto = mean(encoder(X_pos)) -> (2048,)                           |
|    +- neg_proto = mean(encoder(X_neg)) -> (2048,)  [x3 iterations]          |
|                                                                             |
| 5. CLASSIFY EACH QUERY WINDOW                                               |
|    +- prob[i] = softmax(-[dist(query[i], pos), dist(query[i], neg)])[0]     |
|    +- prob_final = mean across 3 iterations -> (~800,)                      |
|                                                                             |
| 6. THRESHOLD & EXTRACT EVENTS (x20 thresholds)                              |
|    +- Binarize: prob > thresh -> [0,0,1,1,1,0,0,...]                        |
|    +- Edge detect: find 0->1 (onset) and 1->0 (offset)                      |
|    +- Convert to timestamps: [(4.04, 4.28), (5.12, 5.47), ...]              |
+-----------------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------------+
| 7. AGGREGATE PREDICTIONS (all audio files, per threshold)                   |
|    +- Eval_raw.csv: all predictions for this threshold                      |
|                                                                             |
| 8. APPLY POST-PROCESSING (x9 configurations per threshold)                  |
|    +- Raw (no filter)                                                       |
|    +- Adaptive: remove if duration < 0.2/0.3/0.4/0.5 x min_support_dur      |
|    +- Fixed: remove if duration < 0.05/0.10/0.15/0.20 seconds               |
|                                                                             |
| 9. DCASE EVALUATION (per configuration)                                     |
|    +- Remove first 5 support shots from ground truth                        |
|    +- Match predictions to ground truth (IoU >= 0.3)                        |
|    +- Count TP, FP, FN                                                      |
|    +- Compute Precision, Recall, F-measure per folder                       |
|    +- Aggregate: harmonic_mean(ME, PB, PB24)                                |
|                                                                             |
| 10. SELECT BEST                                                             |
|     +- val/fmeasure = max(fmeasure across 180 configurations)               |
+-----------------------------------------------------------------------------+
```

## Key Files

| File | Purpose |
|------|---------|
| [test_loader_ada_seglen_better_neg_v2.py](../preprocessing/sequence_data/test_loader_ada_seglen_better_neg_v2.py) | Evaluation dataset construction |
| [lightning_module.py](../archs/v1/lightning_module.py) | `_run_val_event_eval()`, `_evaluate_prototypes()` |
| [evaluation.py](../utils/evaluation.py) | DCASE metrics computation |
| [post_proc.py](../utils/post_proc.py) | Adaptive duration filtering |
| [post_proc_new.py](../utils/post_proc_new.py) | Fixed duration filtering |

## Related Pages

- **[Audio Processing Fundamentals](Audio-Processing-Fundamentals)** - Frames, hop length, segments
- **[Evaluation Metrics](Evaluation-Metrics)** - F1, precision, recall
- **[Post-Processing](Post-Processing)** - Filtering techniques
- **[Episodic Training](Episodic-Training)** - How training differs from evaluation

---

*The evaluation flow transforms trained embeddings into event detections through prototype matching, sliding window inference, thresholding, and post-processing.*
