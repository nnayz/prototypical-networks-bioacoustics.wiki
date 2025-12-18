### What is an episode, intuitively

In few shot learning, an episode is a synthetic mini task that mimics the real problem you will face at test time.

Instead of saying:

> “Here are 32 random samples, learn normally”

you say:

> “Here is a tiny classification problem. Solve it.”

Each episode asks the model:

> “Given k classes and only n examples per class, can you correctly classify new examples from those same classes?”

This is why episodes exist.

They force the network to learn how to compare, not how to memorize.

### Why episodic training is required for DCASE

At evaluation time in DCASE:

You get five examples of a new sound

That sound has never appeared in training

You must detect similar sounds in the same file

If you trained normally, your model would fail because:

Output classes are unseen

Class IDs change per file

You cannot have a fixed classifier head

Episodic training aligns training with this reality.

### Definition of an episode (formal)

An episode is defined by four numbers:

k way: number of classes in the episode

n shot: number of support examples per class

n query: number of query examples per class

distance metric: how similarity is measured

In your setup:

```bash
k_way = 5
n_shot = 5
n_query = 10
```


So one episode contains:

Support set: 5 × 5 = 25 examples

Query set: 5 × 10 = 50 examples

### What happens in one training episode (step by step)

Let’s go through exactly what happens when:

```python
support_x, support_y, query_x, query_y = episode_dataset[i]
```

### Step 1. Sample classes

This means:

Randomly pick 5 distinct animal classes

These classes are different every episode

No overlap with validation or evaluation classes

Conceptually:

“For this episode, pretend these 5 species exist in the world.”

### Step 2. Sample support and query examples per class

For each chosen class:

Split into:

First 5 → support set

Remaining 10 → query set

Important detail:

If a class has fewer than 15 examples, sampling is done with replacement.

This avoids crashing and keeps class balance.

### Step 3. Load audio segments

Each index is passed to DCASEEventDataset.

Inside that dataset:

Load waveform

Crop to event start and end

Convert to log mel spectrogram

Add channel dimension

### Step 4. Time normalization (crop and pad)

Because T varies across events:

```bash
if T > max_frames:
    crop
if T < max_frames:
    pad with zeros
```

Final shape:

```bash
(1, n_mels, max_frames)
```

This is crucial for batching.

### Step 5. Stack tensors

Support tensors:

```python
support_x: (k_way * n_shot, 1, n_mels, T_max)
support_y: (k_way * n_shot)
```


Query tensors:

```python
query_x: (k_way * n_query, 1, n_mels, T_max)
query_y: (k_way * n_query)
```


This completes episode construction.

### 5. What the model does inside one episode

Now the learning starts.

Assume you have an embedding network:

f_theta: (1, n_mels, T) → R^D


### Step 6. Compute embeddings

Apply the network to every example:

```python
Z_support = f_theta(support_x)
Z_query   = f_theta(query_x)
```

Shapes:

```makefile
Z_support: (25, D)
Z_query:   (50, D)
```

### Step 7. Compute class prototypes

For each class c:

```python
prototype[c] = mean(Z_support for class c)
```


Mathematically:

```ini
p_c = (1 / n_shot) * Σ f_theta(x_i)
```


This is the key inductive bias.

> A class is defined by the average of its examples.

### Step 8. Compute distances

For each query embedding z and each prototype p:

```python
d(z, p) = || z - p ||^2
```


or cosine distance.

This gives a distance matrix:

```scss
(50 queries × 5 classes)
```

### Step 9. Predict query labels

Each query is assigned the class of the nearest prototype.

This produces predicted labels.

### Step 10. Compute loss

Usually:

Cross entropy on distances

Or negative log likelihood

Loss compares predicted labels vs query_y.

### Step 11. Backpropagation

Gradients flow through:

- Distance computation

- Prototype averaging

- Embedding network

The network learns:

> “Map acoustically similar sounds close together, regardless of class identity.”

### 6. Why this works

Over thousands of episodes:

- Classes change every time

- Labels are local to the episode

- No global classifier exists

The network cannot cheat.

It must learn how similarity works, not what class is what.

This is exactly what DCASE evaluation requires.

### 7. Key differences from standard training

Standard Training                     Few Shot Episodic Training
Fixed class set                       Classes change per episode
Global labels                         Local labels
One classifier head                   Prototype comparison
Memorization works                    Memorization fails

### 8. Mapping directly to DCASE evaluation

Training episode:

- Synthetic task

- Random classes

- Random examples

Evaluation task:

- Real file

- First five POS events

- One class only

- Same logic, fewer classes

Training is rehearsal.

Evaluation is performance.

### 9. One sentence summary

An episode is a mini world where the model must infer what a class is from only a few examples and then generalize, and episodic training repeatedly forces the model to master that skill.
