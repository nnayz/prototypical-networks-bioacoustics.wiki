# Task Description: Few-Shot Bioacoustic Event Detection

## Overview

This project implements a **few-shot bioacoustic sound event detection system** designed to detect and classify animal vocalizations using only a handful of labeled examples.

## The Problem

### Traditional Sound Event Detection

In traditional supervised learning for sound event detection:
- Models require **hundreds or thousands** of labeled examples per class
- Collecting large labeled datasets for every species/call type is expensive and time-consuming
- Fixed ontologies don't adapt to new species or user-specific requirements

### Few-Shot Learning Approach

Few-shot learning addresses these limitations by:
- Learning from **only 5 labeled examples** (5-shot learning)
- Generalizing to detect similar sounds throughout long recordings
- Adapting quickly to new species or call types without retraining

## Few-Shot Learning Paradigm

### Terminology

| Term | Definition | In This Project |
|------|------------|-----------------|
| **N-way** | Number of classes per training episode | 10 classes |
| **K-shot** | Number of support examples per class | 5 examples |
| **Support Set** | Labeled examples used to build prototypes | 5 segments per class |
| **Query Set** | Unlabeled samples to classify | 5 segments per class |
| **Episode** | One training iteration with N classes and K shots | 10-way 5-shot |

### 5-Shot Setting

In the 5-shot setting:
1. You are given **5 labeled examples** of a target sound (e.g., a bird call)
2. The model must learn from these 5 examples
3. The model detects and classifies similar sounds in the full recording
4. This mimics real-world bioacoustic scenarios where labeled data is scarce

## Bioacoustic Context

### Why Bioacoustics?

Bioacoustic monitoring is crucial for:
- **Biodiversity assessment** - Tracking species presence and abundance
- **Conservation** - Monitoring endangered species
- **Ecological research** - Understanding animal behavior and habitat use
- **Environmental impact** - Assessing human impact on wildlife

### Challenges

Bioacoustic recordings present unique challenges:
- **Noisy environments** - Wind, rain, insects, human activity
- **Overlapping calls** - Multiple species vocalizing simultaneously
- **Temporal variability** - Same species sounds different across contexts
- **Class imbalance** - Rare species have few examples
- **Long recordings** - Hours or days of audio to analyze

## Task Setup

### Input

At test time, you receive:
- **1 audio file** (e.g., 30 minutes to several hours long)
- **5 positive examples** (labeled timestamps of the target sound)
- **Annotations** marking the first 5 occurrences of the class of interest

### Output

The system must predict:
- **Onset times** - When each event starts
- **Offset times** - When each event ends
- **Confidence scores** - Probability that detection is correct

### Evaluation

Performance is measured using:
- **F1-Score** - Harmonic mean of precision and recall
- **Precision** - How many detections are correct
- **Recall** - How many true events are detected
- **PSDS** - Polyphonic Sound Event Detection Score (optional)

→ **[Evaluation Metrics](Evaluation-Metrics)** for detailed metric explanations

## Our Implementation

### Dataset

We use a **subset of the DCASE 2024 Task 5 dataset**:

| Split | Official DCASE | Our Implementation |
|-------|---------------|-------------------|
| Training | 5 folders (BV, HT, JD, MT, WMW) | ✅ Full training set (5 folders) |
| Validation | 6 folders (HB, PB, ME, RD, PB24, PW) | 🔸 Subset: 3 folders (ME, PB, PB24) |
| Evaluation | 8 folders (CHE, CHE23, CT, CW, DC, MGE, MS, QU) | 🔸 Subset: 3 folders (HB, PW, RD) |

→ **[Dataset Info](Dataset-Info)** for detailed statistics and format

### Model Architecture

We implement four neural network architectures:

| Architecture | Description | Best For |
|--------------|-------------|----------|
| **V1** | ResNet baseline | Small datasets, stability |
| **V2** | ResNet + Attention + Augmentation | Better performance with more data |
| **V3** | Audio Spectrogram Transformer | Complex patterns, long-range dependencies |
| **V4** | EfficientNet-B1 encoder | Pretrained encoder, parameter efficiency |

→ **[Architecture Overview](Architecture-Overview)** for comparisons

### Algorithm

We use **Prototypical Networks** (Snell et al., 2017):
1. Extract features from support examples using a neural encoder
2. Compute class prototypes as the mean of support embeddings
3. Classify query points by finding the nearest prototype
4. Train the encoder to minimize classification error

→ **[Prototypical Networks](Prototypical-Networks)** for algorithm details

## Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│                    END-TO-END WORKFLOW                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Feature Extraction (Offline - Run Once)                     │
│     .wav files → Log-mel / PCEN spectrograms → .npy arrays     │
│                                                                 │
│  2. Training (Episodic Training)                                │
│     For each episode:                                           │
│       - Sample N=10 classes                                     │
│       - Sample K=5 support + 5 query per class                  │
│       - Compute prototypes from support examples                │
│       - Classify queries by distance to prototypes              │
│       - Update encoder weights via backprop                     │
│                                                                 │
│  3. Testing (Few-Shot Inference)                                │
│     Given 5 labeled examples:                                   │
│       - Build positive prototype from 5 examples                │
│       - Build negative prototype from unlabeled regions         │
│       - Slide window across audio                               │
│       - Classify each segment via distance to prototypes        │
│       - Threshold predictions → onset/offset events             │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

→ **[Workflow](Workflow)** for step-by-step guide

## DCASE 2024 Task 5

This project is based on **DCASE 2024 Task 5: Few-Shot Bioacoustic Event Detection**.

### Official Challenge

For complete challenge details, visit:
- **Official Website**: [DCASE 2024 Task 5](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection)
- **Paper**: [DCASE 2024 Task 5 Description](https://dcase.community/documents/challenge2024/technical_reports/DCASE2024_baseline_task5.pdf)
- **Baseline Code**: [Official Baseline Repository](https://github.com/c4dm/dcase-few-shot-bioacoustic)

### Key Differences from Official Baseline

Our implementation differs from the official DCASE baseline in several ways:

→ **[DCASE Baseline Comparison](DCASE-Baseline-Comparison)** for detailed comparison

## Applications

Few-shot bioacoustic event detection enables:

1. **Rapid Species Assessment**
   - Detect new species with minimal labeling effort
   - Adapt to field-specific call variations

2. **Monitoring Rare Species**
   - Effective even with few recorded examples
   - Detect rare or endangered species calls

3. **Multi-Site Deployment**
   - Quickly adapt to different recording locations
   - Handle acoustic variations across sites

4. **Citizen Science**
   - Users can define custom classes of interest
   - No need for large labeled datasets

## References

1. **Snell, J., Swersky, K., & Zemel, R.** (2017). Prototypical Networks for Few-shot Learning. *NeurIPS 2017*. [arXiv:1703.05175](https://arxiv.org/abs/1703.05175)

2. **DCASE Challenge**: Detection and Classification of Acoustic Scenes and Events. [https://dcase.community/](https://dcase.community/)

3. **DCASE 2024 Task 5**: Few-Shot Bioacoustic Event Detection. [Task Description](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection)

## Next Steps

Now that you understand the task:
- **[Installation](Installation)** - Set up the project
- **[Prototypical Networks](Prototypical-Networks)** - Learn the algorithm
- **[Episodic Training](Episodic-Training)** - Understand N-way K-shot training
- **[Workflow](Workflow)** - See the end-to-end pipeline

---

*This task combines the challenges of bioacoustics with the efficiency of few-shot learning, making it possible to detect animal sounds with minimal labeled data.*
