# Quick Start Guide

Get up and running in 5 minutes!

## Step 1: Install Dependencies

```bash
# Install using uv
uv sync

# Activate virtual environment
source .venv/bin/activate
```

## Step 2: Extract Features (One Time)

Before training, you need to extract features from audio files:

```bash
g5 extract-features --exp-name my_first_experiment
```

This step:
- Reads all `.wav` audio files
- Converts them to log-mel spectrograms
- Saves them as `.npy` files for fast loading
- Takes 10-30 minutes depending on dataset size

**Note**: You only need to do this once per experiment name!

## Step 3: Train a Model

### Option A: Train V1 (Simple & Fast)

```bash
g5 train v1 --exp-name my_first_experiment
```

- Training time: ~2-3 hours
- Good for: Quick experiments, baseline results

### Option B: Train V2 (Better Accuracy)

```bash
g5 train v2 --exp-name my_first_experiment
```

- Training time: ~4-5 hours
- Good for: Best performance, final submissions

## Step 4: View Results

After training, view your results in MLflow:

```bash
mlflow ui --backend-store-uri outputs/mlflow_experiments/my_first_experiment/mlruns
```

Then open http://localhost:5000 in your browser.

You'll see:
- Training curves (loss, accuracy)
- Validation metrics
- Test results
- Confusion matrices

## Step 5: Test Your Model

```bash
g5 test outputs/mlflow_experiments/my_first_experiment/checkpoints/last.ckpt
```

This runs the model on the test set and prints:
- Overall accuracy
- Per-class accuracy
- Confusion matrix

## Common Questions

**Q: Which version should I use?**  
A: Start with V1 for quick results. Use V2 for best performance.

**Q: How long does training take?**  
A: V1 takes 2-3 hours, V2 takes 4-5 hours (on a GPU).

**Q: Can I change hyperparameters?**  
A: Yes! See [[CLI Guide]] for examples.

**Q: Where are my results saved?**  
A: `outputs/mlflow_experiments/{exp_name}/`

## Next Steps

- Read [[Architecture Comparison]] to understand V1 vs V2
- Check [[CLI Guide]] for advanced options
- See [[V1 Results]] and [[V2 Results]] for expected performance

---

**Ready to dive deeper?** Check out the [[Architecture Comparison]] page!

