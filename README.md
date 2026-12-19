# Random Forest from Scratch
 
A Random Forest classifier implemented from first principles in Python using only NumPy. No scikit-learn or other ML libraries. Every component, from the impurity metric to majority-vote aggregation, is written and tested as its own small function.
 
## Highlights
 
- **Decision tree built from scratch:** recursive tree growth using Gini impurity, with threshold search over every feature.
- **Bagging:** each tree trains on a bootstrap sample (rows drawn with replacement).
- **Feature randomness:** each split considers only a random subset of features, which decorrelates the trees.
- **Majority-vote ensemble:** per-tree predictions are combined into one final prediction per example.
- **Reproducible:** all randomness flows through a seeded `numpy.random.Generator`.
- **Configurable:** `num_trees`, `max_depth`, `min_samples_split`, and `num_features_per_split` are all tunable.
 
## How It Works
 
| Component | Function | Purpose |
|---|---|---|
| Impurity | `impurity` | Gini impurity of a set of labels (0 = pure) |
| Splitting | `split_dataset` | Partition rows into `<= threshold` and `> threshold` |
| Scoring | `split_score` | Impurity reduction (information gain) of a split |
| Search | `best_split` | Exhaustive search for the best feature and threshold |
| Stopping | `should_stop` | Stop on pure node, max depth, or too few samples |
| Leaves | `leaf_prediction` | Majority class at a leaf |
| Training | `build_tree` | Recursively grows a tree as a nested dict |
| Inference | `predict_example_tree`, `predict_tree` | Walk examples down the tree to a leaf |
| Bagging | `bootstrap_sample` | Sample rows with replacement |
| Randomness | `feature_subset` | Pick distinct random feature indices |
| Ensemble | `train_forest`, `combine_predictions`, `predict_forest` | Train many trees, then majority vote |
| Evaluation | `accuracy` | Fraction of correct predictions |
 
## Algorithm Overview
 
1. For each of `num_trees` trees, draw a bootstrap sample of the training data.
2. Grow a tree recursively. At each node, evaluate candidate splits on a random subset of features and pick the one with the largest Gini impurity reduction.
3. Stop splitting when the node is pure, `max_depth` is reached, or the node has fewer than `min_samples_split` samples. Otherwise, create a leaf that predicts the majority class.
4. To predict, run every tree on the input and return the class with the most votes.
 
## Usage
 
```python
import numpy as np
from model import train_forest, predict_forest, accuracy
 
# Synthetic data: label depends on features 0 and 3
rng = np.random.default_rng(0)
X = rng.random((150, 5))
y = ((X[:, 0] + X[:, 3]) > 1.0).astype(int)
 
X_train, y_train = X[:110], y[:110]
X_test, y_test = X[110:], y[110:]
 
forest = train_forest(X_train, y_train, num_trees=15, max_depth=6, random_state=0)
 
print("Test accuracy:", accuracy(predict_forest(forest, X_test), y_test))
```
 
Or run the included demo, which also compares the forest against a single tree:
 
```bash
python scaffold.py
```
 
## Project Structure
 
```
.
├── model.py       # All functions: impurity -> tree -> forest -> accuracy
├── scaffold.py    # Demo: builds synthetic data, trains, and reports accuracy
└── README.md
```
 
## Parameters
 
| Parameter | Default | Description |
|---|---|---|
| `num_trees` | 10 | Number of trees in the forest |
| `max_depth` | 10 | Maximum depth of each tree |
| `min_samples_split` | 2 | Minimum samples required to split a node |
| `num_features_per_split` | `round(sqrt(d))` | Features considered at each split |
| `random_state` | 0 | Seed for reproducibility |
 
## Results
 
Run `python scaffold.py` on the synthetic dataset and record your numbers here:
 
| Model | Train Accuracy | Test Accuracy |
|---|---|---|
| Single decision tree | _fill in_ | _fill in_ |
| Random forest (15 trees) | _fill in_ | _fill in_ |
 
## What I Learned
 
- How Gini impurity and information gain drive decision tree splits.
- Why bagging and feature subsampling reduce the variance and overfitting of a single deep tree.
- Designing a recursive algorithm with clear base cases, and keeping randomness reproducible.
 
## Requirements
 
- Python 3.8+
- NumPy
 
```bash
pip install numpy
```
 
## Possible Extensions
 
- Out-of-bag (OOB) error estimation
- Feature importance scores
- Regression trees (variance reduction)
- Vectorized split search for faster training
