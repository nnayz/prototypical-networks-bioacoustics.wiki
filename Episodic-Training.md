# Episodic Training

Episodic training is the core training paradigm used in few-shot learning. This page explains how N-way K-shot episodic training works and how it differs from traditional supervised learning.

## Traditional vs Episodic Training

### Traditional Supervised Learning

```
┌─────────────────────────────────────────────────────────────────┐
│              TRADITIONAL TRAINING                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Sample random batch of examples                             │
│     Batch = [sample_1, sample_2, ..., sample_N]                │
│                                                                 │
│  2. Forward pass through network                                │
│     predictions = model(batch)                                  │
│                                                                 │
│  3. Compute loss against true labels                            │
│     loss = CrossEntropy(predictions, labels)                    │
│                                                                 │
│  4. Backpropagate and update weights                            │
│                                                                 │
│  ❌ Problem: Doesn't learn to adapt to new classes             │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Episodic Training (N-way K-shot)

```
┌─────────────────────────────────────────────────────────────────┐
│              EPISODIC TRAINING                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Sample N classes randomly                                   │
│     Classes = [Bird_A, Bird_B, ..., Bird_N]                    │
│                                                                 │
│  2. For each class, sample K support + K query examples         │
│     Support: Used to build prototypes                           │
│     Query: Used for classification (like test data)             │
│                                                                 │
│  3. Build prototypes from support examples                      │
│     For each class: prototype = mean(support_embeddings)        │
│                                                                 │
│  4. Classify queries based on distance to prototypes            │
│                                                                 │
│  5. Compute loss and update weights                             │
│                                                                 │
│  ✅ Learns to adapt to new classes from few examples           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## N-way K-shot Terminology

### Configuration in This Project

| Term | Symbol | Value | Meaning |
|------|--------|-------|---------|
| **N-way** | N | 10 | Number of classes per episode |
| **K-shot** | K | 5 | Support examples per class |
| **N-query** | Q | 5 | Query examples per class |

### Episode Structure

An episode is one training iteration:

```
Episode = 10-way 5-shot 5-query

┌─────────────────────────────────────────────────────────────────┐
│                    EPISODE STRUCTURE                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  10 classes (N=10)                                              │
│  ├── Class 1                                                    │
│  │   ├── Support Set: [S₁, S₂, S₃, S₄, S₅]  (K=5)             │
│  │   └── Query Set:   [Q₁, Q₂, Q₃, Q₄, Q₅]  (Q=5)             │
│  │                                                              │
│  ├── Class 2                                                    │
│  │   ├── Support Set: [S₁, S₂, S₃, S₄, S₅]                    │
│  │   └── Query Set:   [Q₁, Q₂, Q₃, Q₄, Q₅]                    │
│  │                                                              │
│  ├── ...                                                        │
│  │                                                              │
│  └── Class 10                                                   │
│      ├── Support Set: [S₁, S₂, S₃, S₄, S₅]                    │
│      └── Query Set:   [Q₁, Q₂, Q₃, Q₄, Q₅]                    │
│                                                                 │
│  Total: 50 support + 50 query = 100 samples per episode        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Support vs Query Sets

### Support Set

The **support set** consists of labeled examples used to build class prototypes:

- **Purpose**: Represent each class in embedding space
- **Size**: K examples per class (K=5 in our case)
- **Usage**: Embedded → Averaged → Prototype
- **Analogy**: Like "reference examples" or "templates"

### Query Set

The **query set** consists of examples to classify:

- **Purpose**: Test the model's ability to generalize
- **Size**: Q examples per class (Q=5 in our case)
- **Usage**: Embedded → Compared to prototypes → Classified
- **Analogy**: Like "test samples" within the episode

### Key Distinction

> **Support = Learn from these**
> **Query = Test on these**

The model doesn't see query labels until after making predictions!

## Episode Construction

### Step-by-Step Process

```python
# Pseudocode for episode construction

def construct_episode(dataset, N=10, K=5, Q=5):
    """
    Construct a single training episode.

    Args:
        dataset: Training dataset
        N: Number of classes (N-way)
        K: Support examples per class (K-shot)
        Q: Query examples per class

    Returns:
        support_x, support_y: Support set features and labels
        query_x, query_y: Query set features and labels
    """
    # 1. Sample N random classes from available classes
    all_classes = dataset.get_all_classes()
    episode_classes = random.sample(all_classes, N)

    # 2. For each selected class, sample K+Q examples
    support_x, support_y = [], []
    query_x, query_y = [], []

    for class_id, class_name in enumerate(episode_classes):
        # Get all examples for this class
        class_examples = dataset.get_examples(class_name)

        # Sample K+Q examples
        selected = random.sample(class_examples, K + Q)

        # Split into support and query
        support_examples = selected[:K]
        query_examples = selected[K:]

        # Add to support set
        support_x.extend(support_examples)
        support_y.extend([class_id] * K)

        # Add to query set
        query_x.extend(query_examples)
        query_y.extend([class_id] * Q)

    return support_x, support_y, query_x, query_y
```

### Class Sampling Strategy

We use **random sampling** for classes:
- Each episode sees a different set of N classes
- Over many episodes, the model sees all classes
- Forces the model to adapt quickly to new class combinations

## Training Loop

### Per-Episode Training

```
For each epoch:
    For each episode (e.g., 2000 episodes):
        ┌─────────────────────────────────────────────────────┐
        │  1. Sample Episode                                  │
        │     - Sample N=10 classes                           │
        │     - Sample K=5 support + Q=5 query per class      │
        │                                                     │
        │  2. Embed Support Examples                          │
        │     support_embeddings = encoder(support_x)         │
        │                                                     │
        │  3. Compute Prototypes                              │
        │     For each of N classes:                          │
        │         prototype_k = mean(support_embeddings_k)    │
        │                                                     │
        │  4. Embed Query Examples                            │
        │     query_embeddings = encoder(query_x)             │
        │                                                     │
        │  5. Compute Distances                               │
        │     distances = distance(query_embeddings, protos)  │
        │                                                     │
        │  6. Classify Queries                                │
        │     logits = -distances                             │
        │     predictions = softmax(logits)                   │
        │                                                     │
        │  7. Compute Loss                                    │
        │     loss = CrossEntropy(predictions, query_y)       │
        │                                                     │
        │  8. Backpropagate                                   │
        │     loss.backward()                                 │
        │     optimizer.step()                                │
        │                                                     │
        └─────────────────────────────────────────────────────┘
```

### Configuration in Our Project

From [`conf/config.yaml`](../conf/config.yaml):

```yaml
train_param:
  k_way: 10              # N = 10 classes per episode
  n_shot: 5              # K = 5 support examples per class
  n_query: 5             # Q = 5 query examples per class
  num_episodes: 2000     # Episodes per epoch

  # Total samples per episode:
  # Support: N × K = 10 × 5 = 50
  # Query:   N × Q = 10 × 5 = 50
  # Total:   100 samples
```

## Identity Batch Sampler

### Purpose

The **Identity Batch Sampler** ensures proper episode construction by keeping support and query examples together.

### Implementation

From [`preprocessing/sequence_data/identity_sampler.py`](../preprocessing/sequence_data/identity_sampler.py):

```python
class IdentityBatchSampler:
    """
    Sampler that returns batches as-is without shuffling.

    Used for episodic training where we need to maintain
    the structure of support and query sets.
    """
    def __init__(self, batch_size, num_batches):
        self.batch_size = batch_size
        self.num_batches = num_batches

    def __iter__(self):
        for i in range(self.num_batches):
            # Return indices for one episode
            start_idx = i * self.batch_size
            yield list(range(start_idx, start_idx + self.batch_size))
```

### Why Identity Sampler?

- **Preserves Episode Structure**: Keeps support/query together
- **No Shuffling**: Maintains class organization
- **Episode Integrity**: Each batch = one complete episode

## Class-Balanced Sampling

### Importance

Each episode must have:
- Exactly N classes
- Exactly K support examples per class
- Exactly Q query examples per class

### Handling Class Imbalance

```python
# Dynamic segment sampling handles class imbalance
class PrototypeDynamicArrayDataSet:
    def __init__(self, annotations, k_way, n_shot, n_query):
        self.k_way = k_way
        self.n_shot = n_shot
        self.n_query = n_query

        # Group examples by class
        self.class_to_examples = defaultdict(list)
        for annotation in annotations:
            self.class_to_examples[annotation['class']].append(annotation)

    def sample_episode(self):
        # Sample k_way classes
        available_classes = list(self.class_to_examples.keys())
        episode_classes = random.sample(available_classes, self.k_way)

        # For each class, sample n_shot + n_query examples
        for class_name in episode_classes:
            examples = self.class_to_examples[class_name]

            # Ensure we have enough examples
            if len(examples) < self.n_shot + self.n_query:
                # Sample with replacement if needed
                selected = random.choices(examples, k=self.n_shot + self.n_query)
            else:
                # Sample without replacement
                selected = random.sample(examples, self.n_shot + self.n_query)

            # ... split into support and query
```

## Validation Episodes

### Different from Training

Validation uses a similar episodic structure but:
- **Fewer episodes**: 200 vs 2000 (for speed)
- **Fixed classes**: Uses validation set classes only
- **No gradient updates**: Forward pass only for evaluation

### Configuration

```yaml
eval_param:
  k_way: 10
  n_shot: 5
  n_query: 5
  num_episodes: 200  # Fewer than training
```

## Why Episodic Training Works

### Advantages

1. **Meta-Learning**
   - Model learns to learn from few examples
   - Generalizes to unseen classes at test time

2. **Realistic Evaluation**
   - Each episode simulates a few-shot task
   - Training mimics deployment scenario

3. **Data Efficiency**
   - Makes use of limited data by creating many episodes
   - Each class seen in many different contexts

4. **Prevents Overfitting**
   - Model can't memorize specific class combinations
   - Forces learning of general similarity metrics

### Comparison to Alternatives

| Method | Data Needed | Adaptation | Generalization |
|--------|-------------|------------|----------------|
| **Episodic Training** | Low | Fast | Excellent |
| Fine-tuning | High | Slow | Limited |
| Transfer Learning | Medium | Medium | Good |
| Traditional Training | Very High | N/A | Poor for new classes |

## Hyperparameters

### Key Configuration Parameters

| Parameter | Default | Impact | Tuning Advice |
|-----------|---------|--------|---------------|
| `k_way` | 10 | Episode difficulty | 5-15 typical |
| `n_shot` | 5 | Support set size | Must match test time |
| `n_query` | 5 | Gradient signal | 1-10 typical |
| `num_episodes` | 2000 | Training diversity | More = better, slower |

### Tuning Guidelines

**Increase k_way** if:
- You have many classes
- You want harder training
- Test time will have many classes

**Increase n_shot** if:
- Test time will have more examples
- You want more stable prototypes

**Increase num_episodes** if:
- Model is underfitting
- You have compute budget

## Implementation Details

### DataModule Configuration

From [`preprocessing/datamodule.py`](../preprocessing/datamodule.py):

```python
class DCASEFewShotDataModule(pl.LightningDataModule):
    def train_dataloader(self):
        dataset = PrototypeDynamicArrayDataSet(
            k_way=self.cfg.train_param.k_way,
            n_shot=self.cfg.train_param.n_shot,
            n_query=self.cfg.train_param.n_query,
        )

        sampler = IdentityBatchSampler(
            batch_size=self.cfg.train_param.k_way *
                      (self.cfg.train_param.n_shot +
                       self.cfg.train_param.n_query),
            num_batches=self.cfg.train_param.num_episodes,
        )

        return DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=self.cfg.runtime.num_workers,
        )
```

## Related Pages

- **[Prototypical Networks](Prototypical-Networks)** - The algorithm used in each episode
- **[Training Guide](Training-Guide)** - How to configure and run training
- **[Configuration](Configuration)** - All configuration parameters
- **[Data Loading](Data-Loading)** - DataModule and dataset implementation

## References

1. **Vinyals, O., et al.** (2016). Matching Networks for One Shot Learning. *NeurIPS 2016*.

2. **Snell, J., Swersky, K., & Zemel, R.** (2017). Prototypical Networks for Few-shot Learning. *NeurIPS 2017*.

3. **Finn, C., Abbeel, P., & Levine, S.** (2017). Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks. *ICML 2017*.

---

*Episodic training is the key to few-shot learning: by training on thousands of mini few-shot tasks, the model learns to adapt quickly to new classes from just a handful of examples.*
