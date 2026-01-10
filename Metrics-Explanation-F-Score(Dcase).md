# Evaluation Metrics Explained in Simple Terms

## Your Task: Bioacoustic Event Detection

You're detecting **animal calls** (like bird songs, whale calls) in audio recordings. Think of it like finding specific sounds in a long audio file.

---

## The Setup

### Ground Truth (What Actually Happened)
Imagine you have a 60-second audio file with a bird singing. The ground truth says:
- **Event 1**: Bird call from 10.0s to 12.5s
- **Event 2**: Bird call from 25.0s to 27.0s
- **Event 3**: Bird call from 45.0s to 47.5s

### Your Model's Predictions
Your model scans the audio and predicts:
- **Prediction 1**: Event from 10.2s to 12.3s
- **Prediction 2**: Event from 24.8s to 27.2s
- **Prediction 3**: Event from 20.0s to 21.0s (WRONG - no bird here!)
- **Prediction 4**: Event from 44.8s to 47.8s

---

## Understanding TP, FP, FN

### True Positive (TP) ✅
**What it means**: You correctly detected a real event.

**Example**:
- Ground truth: Bird call at 10.0s-12.5s
- Your prediction: Event at 10.2s-12.3s
- **Result**: TP ✅ (You found it! The times overlap enough)

**How it's checked**:
- The system calculates **IoU (Intersection over Union)** between your prediction and ground truth
- If IoU ≥ 0.3 (30% overlap), it's a match = TP

**In your example above**:
- Prediction 1 matches Event 1 → **TP = 1**
- Prediction 2 matches Event 2 → **TP = 1**
- Prediction 4 matches Event 3 → **TP = 1**
- **Total TP = 3**

---

### False Positive (FP) ❌
**What it means**: You detected an event that doesn't actually exist (you cried "wolf!" when there was no wolf).

**Example**:
- Ground truth: No event at 20.0s-21.0s
- Your prediction: Event at 20.0s-21.0s
- **Result**: FP ❌ (You detected something that wasn't there - maybe it was just background noise)

**In your example above**:
- Prediction 3 (20.0s-21.0s) doesn't match any ground truth event → **FP = 1**

---

### False Negative (FN) ❌
**What it means**: You missed a real event (a bird sang, but you didn't detect it).

**Example**:
- Ground truth: Bird call at 50.0s-52.0s
- Your prediction: Nothing detected here
- **Result**: FN ❌ (The bird sang, but you missed it)

**In your example above**:
- All 3 ground truth events were matched, so **FN = 0**

**But if you had missed Event 3**:
- Ground truth: Event 3 at 45.0s-47.5s
- Your prediction: Nothing detected
- **Result**: FN = 1 (You missed this event)

---

### True Negative (TN) - Not Used Here
**What it means**: You correctly identified that there's no event (you correctly said "nothing here").

**Why we don't use it**: In event detection, there's infinite "background" time where nothing happens. Counting all the correct "no event" detections would be meaningless and would make metrics misleading.

---

## Real Example from Your Evaluation

Let's say you're evaluating one audio file:

### Ground Truth (after removing first 5 support events):
```
Event 1: 10.0s - 12.5s (bird call)
Event 2: 25.0s - 27.0s (bird call)
Event 3: 45.0s - 47.5s (bird call)
```

### Your Model's Predictions:
```
Prediction 1: 10.2s - 12.3s  → Matches Event 1 (IoU = 0.85) ✅ TP
Prediction 2: 24.8s - 27.2s  → Matches Event 2 (IoU = 0.90) ✅ TP
Prediction 3: 20.0s - 21.0s  → No match (background noise) ❌ FP
Prediction 4: 44.8s - 47.8s  → Matches Event 3 (IoU = 0.88) ✅ TP
```

### Results:
- **TP = 3** (you correctly found all 3 events)
- **FP = 1** (you detected one false alarm)
- **FN = 0** (you didn't miss any events)

---

## How IoU (Intersection over Union) Works

IoU measures how much two time intervals overlap.

### Example 1: Good Match
- Ground truth: 10.0s - 12.5s (duration = 2.5s)
- Your prediction: 10.2s - 12.3s (duration = 2.1s)
- **Intersection**: 10.2s - 12.3s = 2.1s (the overlapping part)
- **Union**: 10.0s - 12.5s = 2.5s (the total span)
- **IoU = 2.1 / 2.5 = 0.84** ✅ (84% overlap - good match!)

### Example 2: Poor Match
- Ground truth: 10.0s - 12.5s
- Your prediction: 10.0s - 10.5s
- **Intersection**: 10.0s - 10.5s = 0.5s
- **Union**: 10.0s - 12.5s = 2.5s
- **IoU = 0.5 / 2.5 = 0.20** ❌ (20% overlap - too low, not a match)

### Example 3: No Overlap
- Ground truth: 10.0s - 12.5s
- Your prediction: 15.0s - 17.0s
- **Intersection**: 0s (they don't overlap)
- **IoU = 0** ❌ (no match)

**Threshold**: IoU must be ≥ 0.3 (30%) to count as a match.

---

## Calculating Precision, Recall, and F-Measure

### Precision: "When you say there's an event, how often are you right?"

**Formula**: `Precision = TP / (TP + FP)`

**Meaning**: Out of all your predictions, how many were correct?

**Example**:
- You made 4 predictions
- 3 were correct (TP = 3)
- 1 was wrong (FP = 1)
- **Precision = 3 / (3 + 1) = 3/4 = 0.75 = 75%**

**Interpretation**: When you detect an event, you're right 75% of the time.

---

### Recall: "Did you find all the real events?"

**Formula**: `Recall = TP / (TP + FN)`

**Meaning**: Out of all the real events, how many did you find?

**Example**:
- There were 3 real events
- You found all 3 (TP = 3)
- You missed 0 (FN = 0)
- **Recall = 3 / (3 + 0) = 3/3 = 1.0 = 100%**

**Interpretation**: You found all the events! Perfect recall.

**Another Example** (if you missed one):
- There were 3 real events
- You found 2 (TP = 2)
- You missed 1 (FN = 1)
- **Recall = 2 / (2 + 1) = 2/3 = 0.67 = 67%**

**Interpretation**: You only found 67% of the real events.

---

### F-Measure (F0.5): The Overall Score

**Formula**: `F-Measure = TP / (TP + 0.5 × (FP + FN))`

**Why 0.5?**: This is F0.5, which **weights precision more than recall**. It cares more about "being right when you predict" than "finding everything".

**Example 1: Good Performance**
- TP = 3, FP = 1, FN = 0
- **F-Measure = 3 / (3 + 0.5 × (1 + 0)) = 3 / (3 + 0.5) = 3 / 3.5 = 0.857 = 85.7%**

**Example 2: Many False Positives**
- TP = 3, FP = 10, FN = 0
- **F-Measure = 3 / (3 + 0.5 × (10 + 0)) = 3 / (3 + 5) = 3 / 8 = 0.375 = 37.5%**
- Lower because of many false alarms!

**Example 3: Missing Events**
- TP = 2, FP = 1, FN = 1
- **F-Measure = 2 / (2 + 0.5 × (1 + 1)) = 2 / (2 + 1) = 2 / 3 = 0.667 = 66.7%**

**Example 4: Your Current Performance (from evaluation)**
- TP = 9, FP = 6207, FN = 576
- **F-Measure = 9 / (9 + 0.5 × (6207 + 576)) = 9 / (9 + 3391.5) = 9 / 3400.5 = 0.0026 = 0.26%**
- Very low because:
  - Too many false positives (6207!)
  - Missing many events (576)

---

## Why F0.5 (Not F1)?

**F1 Score** (beta=1): `TP / (TP + 0.5 × (FP + FN))` - Equal weight to precision and recall

**F0.5 Score** (beta=0.5): `TP / (TP + 0.5 × (FP + FN))` - **More weight to precision**

**Why DCASE uses F0.5**:
- In bioacoustics, **false alarms are costly** (scientists waste time checking wrong detections)
- Better to miss some events than to have many false alarms
- F0.5 penalizes false positives more heavily

**Example**:
- **Scenario A**: TP=10, FP=5, FN=5
  - F0.5 = 10 / (10 + 0.5×(5+5)) = 10/15 = 66.7%
- **Scenario B**: TP=10, FP=20, FN=0
  - F0.5 = 10 / (10 + 0.5×(20+0)) = 10/20 = 50.0%
- Even though Scenario B found all events (perfect recall), it has a lower F0.5 because of false positives!

---

## Your Evaluation Results Explained

From your validation set evaluation:
- **TP = 9**: You correctly found 9 real events
- **FP = 6207**: You had 6207 false alarms (detected events that weren't there)
- **FN = 576**: You missed 576 real events
- **Precision = 9 / (9 + 6207) = 0.14%**: When you predict an event, you're right only 0.14% of the time!
- **Recall = 9 / (9 + 576) = 1.54%**: You only found 1.54% of all real events
- **F-Measure = 9 / (9 + 0.5×(6207+576)) = 0.26%**: Overall very poor performance

**What this means**:
- Your model is detecting almost everything as an event (6207 false positives!)
- It's missing most real events (576 false negatives)
- The threshold (0.5) is way too low - it's triggering on background noise

---

## Visual Example

```
Audio Timeline (60 seconds):
|----|----|----|----|----|----|----|----|----|----|
0s   10s  20s  30s  40s  50s  60s

Ground Truth Events:
[====] Event 1 (10-12.5s)
              [==] Event 2 (25-27s)
                        [===] Event 3 (45-47.5s)

Your Predictions:
[===] Prediction 1 (10.2-12.3s) → ✅ TP (matches Event 1)
[==]  Prediction 2 (24.8-27.2s) → ✅ TP (matches Event 2)
[=]   Prediction 3 (20-21s)     → ❌ FP (no event here!)
[===] Prediction 4 (44.8-47.8s) → ✅ TP (matches Event 3)

Results:
- TP = 3 (found all events)
- FP = 1 (one false alarm)
- FN = 0 (didn't miss any)
- Precision = 3/4 = 75%
- Recall = 3/3 = 100%
- F-Measure = 3 / (3 + 0.5×(1+0)) = 85.7%
```

---

## Key Takeaways

1. **TP**: You correctly found a real event ✅
2. **FP**: You detected something that wasn't there ❌ (false alarm)
3. **FN**: You missed a real event ❌ (missed detection)
4. **Precision**: How often you're right when you predict
5. **Recall**: How many real events you found
6. **F-Measure**: Overall score (F0.5 weights precision more)

**Your problem**: Too many false positives (6207) because the threshold is too low and the model wasn't trained to distinguish events from background noise.

