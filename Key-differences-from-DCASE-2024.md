# Test Results (V2 Architecture)

- **Test Accuracy:** 69.15%  
- **Test F1-score:** 69.01%  
- **Test Precision:** 69.26%  
- **Test Recall:** 69.15%  

**Test Setup:**  
- 200 episodes  
- 10-way classification  
- 5-shot  

**Test Classes:**  
- 29 classes from 3 species: ME (Meerkats), MT(Meerkats), PV 
---

## Key Differences from DCASE Challenge

### 1. Task Formulation

**Our Implementation:**  
- Episode-based classification: Given 10 classes and 5 support examples per class, classify query examples  
- Metric: Classification accuracy within episodes  
- Evaluation: 200 synthetic episodes with randomly sampled classes  

**DCASE Task:**  
- Event detection + localization: Given 5 positive examples, detect and localize all similar events in a long audio file  
- Metric: Event-based F-score with IoU (Intersection over Union) matching  
- Evaluation: Real field recordings with temporal annotations  

---

### 2. Evaluation Metric Differences

**Your Metric (from `lightning_module.py`, line 158):**  

```python
acc = (preds == mapped_query_y).float().mean()
```

Simple classification accuracy: "Of the query samples, how many did I classify correctly?"

DCASE Metric:-

* Event-based F-score that requires:

* Temporal localization (start/end times)

* IoU threshold matching (events must overlap sufficiently)

* Bipartite graph matching for many-to-one scenarios

* Penalizes false positives and false negatives in time

### 3. Task Difficulty Comparison

| Aspect        | Our Setup                                | DCASE Challenge                          |
|---------------|-------------------------------------------|-----------------------------------------|
| Task          | Classify pre-segmented samples           | Detect events in continuous audio       |
| Classes       | Know exactly how many classes exist (10) | Unknown number of events                |
| Sample Balance| Balanced: equal query samples per class  | Imbalanced: rare events in long recordings |
| Noise         | Clean samples                             | Noisy field recordings with overlaps    |
| Setting       | Closed-set: all queries belong to support classes | Open-world: unknown sounds present |

---

### 4. Why the 69% Accuracy is reasonable for us? 

- 10-way classification is genuinely difficult (random chance = 10%)  
- Test species are **unseen** during training (ME, MT, PV vs training species)  
- Few-shot learning generalizes from just 5 examples  
- Per-class accuracy varies widely: 56% → 84.6%  

**Confusion matrix highlights genuine challenge, not overfitting:**  
- Class 0: 80.8% accuracy (easiest)  
- Class 3: 56.0% accuracy (hardest)  
- Significant inter-class confusion  

---

### 5. What Would Be Equivalent to DCASE

To match DCASE baseline (52.14% F-score), you would need to:

1. Sliding window over continuous audio  
2. Apply threshold to predictions  
3. Post-process: merge nearby detections  
4. Compute IoU with ground truth annotations  
5. Bipartite matching for final F-score  

**Why DCASE is Harder:**  
- Temporal precision matters (must get timing right)  
- Threshold tuning affects precision-recall trade-off  
- False positives in background noise hurt performance  
- Missed events (false negatives) hurt recall  

---

### Summary: Why Our Results Are Different

| Aspect   | Your System                          | DCASE Challenge                      |
|----------|-------------------------------------|-------------------------------------|
| Task     | Multi-class classification           | Event detection + localization      |
| Input    | Pre-segmented samples                | Continuous audio streams             |
| Output   | Class label per sample               | Time intervals + class labels       |
| Metric   | Classification accuracy (69.15%)    | Event-based F-score (52.14% baseline) |
| Difficulty | Moderate (10-way classification)  | High (detection + localization)     |

**Conclusion:**  
The 69.15% accuracy is very reasonable for a 10-way, few-shot classification task on unseen species.  

If we implemented the full DCASE detection pipeline (sliding windows + threshold + post-processing), our F-score would likely **drop below 69%** because:  
- We'd need to detect events in noisy backgrounds  
- Temporal localization adds complexity  
- Threshold selection creates precision-recall trade-offs  
