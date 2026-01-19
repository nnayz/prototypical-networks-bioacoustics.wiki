# Negative Contrastive Training

This page explains how negative samples are used during training and whether the model pushes embeddings away from negative prototypes.

## Overview

Negative contrastive training adds **negative samples** (non-target sounds) alongside positive samples during training. This helps the model learn not just "what the bird sounds like" but also "what the bird does NOT sound like."

## Enabling Negative Contrast

```yaml
# In config.yaml
train_param:
  negative_train_contrast: true   # Enable negative contrast
  use_csv_neg_annotations: false  # Use gap-based or CSV NEG annotations
```

## How Negatives Are Extracted

### Method 1: Gap-Based (Default)

Negatives are extracted from **gaps between consecutive positive events**:

```
Timeline of a training file:

    |--POS1--|     |--POS2--|     |--POS3--|
    0.5    0.8     1.5    1.9     3.0    3.5

Gap-based negatives:
         ^^^^^^^^       ^^^^^^^^^
         NEG1           NEG2
       (0.8-1.5)      (1.9-3.0)

Logic: If these gaps don't contain the bird call, they must be "background"
```

### Method 2: CSV NEG Annotations

Uses explicit `NEG` labels from annotation files:

```csv
Starttime,Endtime,Q_BirdSpeciesA
0.5,0.8,POS
1.0,1.3,NEG    <- Explicitly labeled as negative
1.5,1.9,POS
2.2,2.5,NEG    <- Explicitly labeled as negative
3.0,3.5,POS
```

**Finding**: CSV NEG annotations significantly outperform gap-based negatives (+7.42 F1).

## Training with Negative Contrast

### Label Scheme

When `negative_train_contrast=True`, labels are modified:

```python
# Without negative contrast:
# Labels: [0, 1, 2, 3, ...] = class indices

# With negative contrast:
# Even numbers = POSITIVE classes
# Odd numbers = NEGATIVE classes (paired with their positive)

# Example for BirdA (class 0):
#   BirdA positive samples -> label 0
#   BirdA negative samples -> label 1
#
# Example for BirdB (class 1 originally, now class 2):
#   BirdB positive samples -> label 2
#   BirdB negative samples -> label 3
```

### Batch Construction

```python
def __getitem__(self, class_name):
    if negative_train_contrast:
        segment_pos = self.select_positive(class_name)
        segment_neg = self.select_negative(class_name)
        return (
            segment_pos,                    # Positive segment
            segment_neg,                    # Negative segment
            class_idx * 2,                  # Positive label (even)
            class_idx * 2 + 1,              # Negative label (odd)
        )
```

**Episode structure with negative contrast**:
```
10-way 5-shot episode:
- 10 positive classes (even labels: 0, 2, 4, ..., 18)
- 10 negative classes (odd labels: 1, 3, 5, ..., 19)
- Total: 20 "classes" for prototype computation

Batch size: 10 classes x 5 support x 2 (pos+neg) = 100 pos + 100 neg = 200 samples
```

## Prototypical Loss with Negatives

### Standard Loss (Without Negatives)

```python
def prototypical_loss(_input, target, n_support):
    # Compute prototypes for each class
    prototypes = compute_prototypes(support_samples)  # (10, 2048)

    # Classify queries by distance to prototypes
    dists = euclidean_dist(query_samples, prototypes)  # (50, 10)

    # Loss: query should be closest to its own prototype
    log_p_y = F.log_softmax(-dists, dim=1)
    loss = -log_p_y[query_idx, correct_class].mean()
```

### Loss with Negative Filtering

**File**: [loss.py](../utils/loss.py)

```python
def prototypical_loss_filter_negative(_input, target, n_support):
    # Get all classes (both positive and negative)
    classes = torch.unique(target)  # [0, 1, 2, 3, ..., 19]

    # Separate positive classes (even numbers)
    pos_classes = classes[~(classes % 2 == 1)]  # [0, 2, 4, ..., 18]

    # Compute prototypes for ALL classes (pos AND neg)
    prototypes = compute_prototypes(all_classes)  # (20, 2048)
    # prototypes[0] = BirdA positive prototype
    # prototypes[1] = BirdA negative prototype
    # prototypes[2] = BirdB positive prototype
    # prototypes[3] = BirdB negative prototype
    # ...

    # BUT: Only use POSITIVE samples as queries
    query_samples = get_queries_for(pos_classes)  # Only positive queries

    # Compute distance from each query to ALL prototypes
    dists = euclidean_dist(query_samples, prototypes)  # (50, 20)

    # Softmax over ALL prototypes (including negatives)
    log_p_y = F.log_softmax(-dists, dim=1)

    # Loss: query should be closest to its OWN positive prototype
    loss = -log_p_y[query_idx, correct_pos_prototype].mean()
```

## Does the Model Push Away from Negatives?

**YES, implicitly through softmax!**

### How Softmax Creates Competition

```
Query: BirdA positive sample

Distances to prototypes:
  - BirdA_pos prototype: 1.2  (should be SMALLEST)
  - BirdA_neg prototype: 3.5
  - BirdB_pos prototype: 4.1
  - BirdB_neg prototype: 4.8
  - BirdC_pos prototype: 5.2
  - ...

Softmax(-distances):
  prob_BirdA_pos = 0.72  <- HIGHEST (closest)
  prob_BirdA_neg = 0.08
  prob_BirdB_pos = 0.05
  ...

Loss = -log(0.72) = 0.33

To MINIMIZE loss, the model must:
  1. Pull BirdA query CLOSER to BirdA_pos prototype (decrease distance)
  2. Push BirdA query FARTHER from ALL other prototypes, INCLUDING BirdA_neg
```

### Visual Explanation

```
                    Embedding Space (2D visualization)

BEFORE training:

    BirdA_neg o          o BirdB_pos

                   x BirdA query (positive sample)

    BirdA_pos o                    o BirdB_neg


AFTER training (what we want):

    BirdA_neg o                    o BirdB_pos
              \ pushed apart
               \
                x BirdA query
               / pulled together
              /
    BirdA_pos o                    o BirdB_neg


The softmax loss naturally achieves both:
- Pulling towards correct prototype (BirdA_pos)
- Pushing away from ALL incorrect prototypes (including BirdA_neg)
```

## Why Include Negatives?

### Without Negatives

```
The model only learns: "BirdA sounds like THIS"

Problem: Silence or background noise might accidentally be
close to the BirdA prototype in embedding space.

Embedding space:
+-----------------------------------+
|                                   |
|     o BirdA_pos                   |
|         ^                         |
|    background noise might         |
|    accidentally be close          |
|                                   |
+-----------------------------------+
```

### With Negatives

```
The model learns: "BirdA sounds like THIS, but NOT like THAT"

The negative prototype occupies the "non-bird" region.

Embedding space:
+-----------------------------------+
|                                   |
|     o BirdA_pos                   |
|                                   |
|                 o BirdA_neg       |<- background/silence
|                                   |
+-----------------------------------+

Now there's clear separation between "bird" and "not bird"
```

## Experimental Results

| Configuration | F1-Score | Precision | Recall |
|--------------|----------|-----------|--------|
| v1-logmel-f (no neg contrast) | 40.49 | 39.21% | 41.85% |
| v1-logmel-neg-contrast-f | 34.62 | 26.89% | 48.55% |
| v1-pcen-f (no neg contrast) | 40.22 | 36.69% | 44.49% |
| v1-pcen-neg-contrast-f | 34.20 | 25.54% | 51.74% |

**Finding**: Negative contrast loss **hurts** performance on this task:
- Increases recall (model detects more)
- Severely decreases precision (too many false positives)
- Net decrease in F1 by ~6 points

**Hypothesis**: The gap-based negatives may include some actual bird sounds, confusing the model. This is why **CSV NEG annotations** perform much better.

## CSV NEG vs Gap-Based

| Configuration | F1-Score | Precision | Recall |
|--------------|----------|-----------|--------|
| v1-pcen-f (gap-based) | 40.22 | 36.69% | 44.49% |
| v1-pcen-neg-csv-f (CSV NEG) | 47.64 | 52.04% | 43.93% |
| v1-pcen-neg-csv-kway-15-f | **48.93** | **57.88%** | 42.37% |

**Finding**: CSV NEG annotations provide **cleaner** negative samples:
- +7.42 F1 improvement
- +15.35% precision improvement
- Recall maintained

## Configuration

```yaml
train_param:
  # Enable/disable negative contrast during training
  negative_train_contrast: true

  # Use explicit NEG annotations from CSV (recommended)
  use_csv_neg_annotations: true

  # Episode configuration
  k_way: 15        # Number of classes per episode
  n_shot: 5        # Support samples per class
  num_episodes: 2000
```

## Summary

| Aspect | Without Negative Contrast | With Negative Contrast |
|--------|--------------------------|------------------------|
| **Labels** | Sequential (0, 1, 2, ...) | Even=pos, Odd=neg |
| **Prototypes** | Only positive | Both pos and neg |
| **Queries** | All samples | Only positive samples |
| **Loss** | Softmax over pos prototypes | Softmax over ALL prototypes |
| **Effect** | Learn class similarity | Learn class + non-class |

## Recommendations

1. **Use CSV NEG annotations** instead of gap-based when available
2. **Avoid negative contrast loss** with gap-based negatives (hurts precision)
3. **Focus on quality** of negative samples over quantity

## Related Pages

- **[Episodic Training](Episodic-Training)** - N-way K-shot training
- **[Prototypical Networks](Prototypical-Networks)** - Core algorithm
- **[Results](Results)** - Performance comparison
- **[Data Loading](Data-Loading)** - Dataset implementation

---

*Negative contrastive training teaches the model what sounds are NOT the target class. Quality of negative samples matters significantly - use CSV NEG annotations when available.*
