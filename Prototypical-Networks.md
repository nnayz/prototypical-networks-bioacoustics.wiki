# Prototypical Networks

Prototypical Networks are the core algorithm used in this project for few-shot bioacoustic event detection. This page explains how they work and why they're effective for learning from limited data.

## The Core Idea

> **"Similar things should be close together in embedding space"**

Prototypical Networks learn an embedding space where classification is performed by computing distances to class prototypes (centroids). A prototype is simply the mean of all support examples for a class.

## How It Works

### Three Simple Steps

```
┌─────────────────────────────────────────────────────────────────┐
│              PROTOTYPICAL NETWORK WORKFLOW                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Step 1: EMBED                                                  │
│    Pass all support examples through the neural encoder        │
│                                                                 │
│    Bird A samples → Encoder → [e₁, e₂, e₃, e₄, e₅]            │
│    Bird B samples → Encoder → [e₆, e₇, e₈, e₉, e₁₀]           │
│                                                                 │
│  Step 2: COMPUTE PROTOTYPES                                     │
│    Average embeddings for each class                            │
│                                                                 │
│    Prototype_A = mean([e₁, e₂, e₃, e₄, e₅])                   │
│    Prototype_B = mean([e₆, e₇, e₈, e₉, e₁₀])                  │
│                                                                 │
│  Step 3: CLASSIFY                                               │
│    Find nearest prototype for query samples                     │
│                                                                 │
│    Query → Encoder → embedding                                  │
│    Distance to Prototype_A = 2.3                                │
│    Distance to Prototype_B = 4.1                                │
│    → Classify as Bird A (closest prototype)                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Mathematical Foundation

### Prototype Computation

For a class $k$ with support set $S_k$, the prototype is the mean embedding:

$$c_k = \frac{1}{|S_k|} \sum_{(x_i, y_i) \in S_k} f_\phi(x_i)$$

Where:
- $c_k$ is the prototype (centroid) for class $k$
- $f_\phi$ is the embedding function (our neural network encoder)
- $|S_k|$ is the number of support examples in class $k$ (in our case, always 5)
- $x_i$ is a support example (audio segment)

### Classification

A query point $x$ is classified using softmax over negative distances:

$$p(y = k | x) = \frac{\exp(-d(f_\phi(x), c_k))}{\sum_{k'} \exp(-d(f_\phi(x), c_{k'}))}$$

Where $d(\cdot, \cdot)$ is a distance function (Euclidean, Cosine, or Learnable).

### Loss Function

The training loss is cross-entropy over query predictions:

$$\mathcal{L} = -\log p(y = k | x)$$

Where $k$ is the true class of query $x$.

## Why Use the Mean?

The choice of mean (not median, mode, or other statistics) is theoretically motivated:

> When using Bregman divergences (including squared Euclidean distance), the mean is the optimal representative that minimizes total distance to all points in the cluster.

This makes the prototype the **best representative** of all support examples.

## Embedding Space Visualization

```
Embedding Space (2D visualization of high-dimensional space):

        Class A (Bird 1)
         ●  ●  ●
        ●  ★A  ●
         ●  ●

                              Class B (Bird 2)
                                ●  ●  ●
                               ●  ★B  ●
                                ●  ●

               ◆ query

     ● = support embeddings
     ★ = prototypes (class centers)
     ◆ = query to classify

     Distance(query, ★A) = 1.8  ← Closest!
     Distance(query, ★B) = 4.2

     → Classify as Class A
```

## Implementation in Our Project

### V1: Fixed Euclidean Distance

**File**: [`archs/v1/arch.py`](../archs/v1/arch.py)

V1 uses squared Euclidean distance:

$$d^2(x, y) = \sum_{i=1}^{D} (x_i - y_i)^2$$

**Properties**:
- ✅ Simple and intuitive
- ✅ Works well with normalized embeddings
- ✅ Proven effective for few-shot learning
- ⚠️ Sensitive to scale of embedding dimensions

### V2: Learnable Distance Metric

**File**: [`archs/v2/arch.py`](../archs/v2/arch.py)

V2 uses an MLP to learn a task-specific distance:

$$d(x, y) = \text{MLP}([x; y])$$

Where $[x; y]$ is the concatenation of query and prototype embeddings.

**Properties**:
- ✅ Learns which embedding dimensions are important
- ✅ Can capture non-linear relationships
- ✅ More flexible than fixed metrics
- ⚠️ Requires more data to train effectively
- ⚠️ Risk of overfitting on small datasets

### V3: Transformer Embeddings

**File**: [`archs/v3/arch.py`](../archs/v3/arch.py)

V3 uses transformer-based embeddings with fixed distance metric.

## Training: Episodic Learning

### Training Episode Structure

```
Episode = 10-way 5-shot

1. Sample 10 random classes from training set

2. For each class, sample 5 support + 5 query segments
   ┌───────────────────────────────────────────────────────┐
   │ Class 1:  [S₁, S₂, S₃, S₄, S₅]  [Q₁, Q₂, Q₃, Q₄, Q₅]│
   │ Class 2:  [S₁, S₂, S₃, S₄, S₅]  [Q₁, Q₂, Q₃, Q₄, Q₅]│
   │ Class 3:  [S₁, S₂, S₃, S₄, S₅]  [Q₁, Q₂, Q₃, Q₄, Q₅]│
   │ ...                                                   │
   │ Class 10: [S₁, S₂, S₃, S₄, S₅]  [Q₁, Q₂, Q₃, Q₄, Q₅]│
   └───────────────────────────────────────────────────────┘

3. Encode all segments

4. Compute 10 prototypes (one per class) from support examples

5. Classify all 50 queries based on distance to prototypes

6. Compute loss and backpropagate

7. Update encoder weights
```

→ **[Episodic Training](Episodic-Training)** for detailed explanation

## Inference: Few-Shot Detection

At test time, given 5 labeled positive examples:

```
┌─────────────────────────────────────────────────────────────────┐
│                    INFERENCE WORKFLOW                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Build Positive Prototype                                    │
│     5 labeled segments → Encoder → Mean → prototype_pos        │
│                                                                 │
│  2. Build Negative Prototype                                    │
│     Sample N unlabeled segments → Encoder → Mean → proto_neg   │
│                                                                 │
│  3. Slide Window Across Audio                                   │
│     For each window:                                            │
│       - Extract features                                        │
│       - Pass through encoder                                    │
│       - Compute distance to both prototypes                     │
│       - Classify as POS or NEG                                  │
│                                                                 │
│  4. Post-Process                                                │
│     - Threshold probabilities                                   │
│     - Merge consecutive detections                              │
│     - Output onset/offset times                                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Why Prototypical Networks for Bioacoustics?

### Advantages

1. **Data Efficient**
   - Works with just 5 examples per class
   - Perfect for rare species with limited recordings

2. **Fast Adaptation**
   - No retraining needed for new species
   - Just provide 5 examples and compute new prototypes

3. **Interpretable**
   - Prototypes can be visualized
   - Distances are interpretable as similarity

4. **Simple and Stable**
   - Fewer hyperparameters than meta-learning alternatives
   - Less prone to overfitting

### Limitations

1. **Assumes Spherical Clusters**
   - Prototypes assume classes form round clusters in embedding space
   - May not work well if classes have complex multimodal distributions

2. **Equal Weighting**
   - All support examples contribute equally to the prototype
   - Noisy examples can degrade the prototype

3. **Fixed Support Size**
   - Designed for fixed K-shot (in our case, always 5)
   - Performance may vary with different numbers of examples

## Distance Metrics Comparison

| Metric | Formula | Properties | Best For |
|--------|---------|------------|----------|
| **Euclidean** | $\sqrt{\sum (x_i - y_i)^2}$ | Sensitive to scale | General use, V1 |
| **Cosine** | $1 - \frac{x \cdot y}{\\|x\\| \\|y\\|}$ | Scale-invariant | Normalized embeddings |
| **Learnable** | $\text{MLP}([x; y])$ | Task-specific | Large datasets, V2 |

## Code Example

### Computing Prototypes

```python
def compute_prototypes(embeddings, labels):
    """
    Compute class prototypes from support embeddings.

    Args:
        embeddings: (N, D) tensor of embeddings
        labels: (N,) tensor of class labels

    Returns:
        prototypes: (num_classes, D) tensor
        class_ids: (num_classes,) tensor
    """
    class_ids = torch.unique(labels)
    prototypes = []

    for c in class_ids:
        mask = labels == c
        class_embeddings = embeddings[mask]
        prototype = class_embeddings.mean(dim=0)
        prototypes.append(prototype)

    return torch.stack(prototypes), class_ids
```

### Computing Distances

```python
def euclidean_distance(queries, prototypes):
    """
    Compute squared Euclidean distance between queries and prototypes.

    Args:
        queries: (N_q, D) tensor
        prototypes: (N_c, D) tensor

    Returns:
        distances: (N_q, N_c) tensor
    """
    N_q, N_c, D = queries.size(0), prototypes.size(0), queries.size(1)

    # Expand dimensions for broadcasting
    queries_exp = queries.unsqueeze(1).expand(N_q, N_c, D)
    protos_exp = prototypes.unsqueeze(0).expand(N_q, N_c, D)

    # Compute squared distance
    return torch.pow(queries_exp - protos_exp, 2).sum(dim=2)
```

## Related Pages

- **[Episodic Training](Episodic-Training)** - How N-way K-shot training works
- **[V1 Architecture](V1-Architecture)** - ResNet encoder implementation
- **[V2 Architecture](V2-Architecture)** - Enhanced version with learnable distance
- **[Training Guide](Training-Guide)** - How to train prototypical networks

## References

1. **Snell, J., Swersky, K., & Zemel, R.** (2017). Prototypical Networks for Few-shot Learning. *NeurIPS 2017*. [arXiv:1703.05175](https://arxiv.org/abs/1703.05175)

2. **Vinyals, O., et al.** (2016). Matching Networks for One Shot Learning. *NeurIPS 2016*.

3. **Finn, C., Abbeel, P., & Levine, S.** (2017). Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks. *ICML 2017*.

---

*Prototypical Networks provide an elegant and effective solution for few-shot learning by leveraging the simple idea that similar examples should cluster together in embedding space.*
