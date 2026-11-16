# 🌲 Random Forest from Scratch

**A complete Random Forest classifier built from first principles in Python: impurity math, recursive tree building, bootstrap sampling, feature subsampling and majority voting, with no ML libraries doing the work.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Topic](https://img.shields.io/badge/Topic-Ensemble%20Learning-2E8B57)
![Built on](https://img.shields.io/badge/Practice%20platform-Deep--ML-6C4CF1)
![Steps](https://img.shields.io/badge/Steps%20completed-15%2F15-brightgreen)

---

## 📌 Overview

Random Forest is one of the most reliable classical machine learning models, and it is easy to use as a black box. This project opens the box. Starting from the impurity calculation behind a single decision tree, it builds up to a **bagged ensemble of trees that votes on predictions**, implementing every core idea by hand:

- **Decision-tree induction:** impurity, candidate splits, split scoring, best-split search, stopping rules
- **Recursion:** growing a tree top-down and predicting by traversing it
- **Bagging:** bootstrap sampling of training rows
- **Random subspace method:** random feature subsets considered at each split
- **Ensembling:** majority-vote aggregation across trees

> **Why build it from scratch?** Writing each piece clarifies *why* Random Forests work: bootstrap sampling decorrelates trees, feature subsampling reduces correlation further, and voting averages away individual-tree variance.

---

## 🧠 How It Works

```
Training data
     │
     ├─► bootstrap_sample ──► feature_subset ──► build_tree ─┐
     ├─► bootstrap_sample ──► feature_subset ──► build_tree ─┤  train_forest
     └─► ...  (n_trees)                                      ┘
                                                              │
New example ──► predict_example_tree (each tree) ──► combine_predictions (majority vote) ──► final label
```

**Inside a single tree** (`build_tree`):
1. `impurity` measures how mixed the labels are at a node.
2. `split_dataset` partitions rows on a feature and threshold.
3. `split_score` scores a split by the impurity reduction it achieves.
4. `best_split` searches candidate features and thresholds for the highest-scoring split.
5. `should_stop` ends growth (for example pure node, depth limit, or too few samples).
6. `leaf_prediction` assigns the class at a leaf.

**Across the forest:**
`bootstrap_sample` → `feature_subset` → `train_forest` → `predict_forest` (via `combine_predictions`) → `accuracy`.

---

## 🗂️ Implementation Steps

All 15 steps are implemented.

| # | Function | Purpose |
|---|---|---|
| 1 | `impurity` | Node impurity from class label proportions |
| 2 | `split_dataset` | Split rows into left and right groups on a feature and threshold |
| 3 | `split_score` | Impurity reduction achieved by a split |
| 4 | `best_split` | Find the best feature and threshold |
| 5 | `should_stop` | Stopping criteria for recursion |
| 6 | `leaf_prediction` | Class prediction at a leaf |
| 7 | `build_tree` | Recursive tree construction |
| 8 | `predict_example_tree` | Predict one example by traversing a tree |
| 9 | `predict_tree` | Predict all examples with one tree |
| 10 | `bootstrap_sample` | Sample training rows with replacement |
| 11 | `feature_subset` | Randomly select features per split |
| 12 | `train_forest` | Train an ensemble of trees |
| 13 | `combine_predictions` | Majority vote across trees |
| 14 | `predict_forest` | Forest-level prediction |
| 15 | `accuracy` | Evaluation metric |

---

## 🚀 Quick Start

```bash
git clone https://github.com/Utkarshmishra2k2/random-forest-from-scratch.git
cd random-forest-from-scratch
python scaffold.py
```

## 📁 Repository Structure

```
random-forest-from-scratch/
├── model.py       # Implementation of the 15 functions
├── scaffold.py    # Entry point: run this to execute the steps
├── docs/          # Supporting documentation
└── README.md
```

---

## 📊 Results

<!-- Replace with your real output. Example format:
| Model | Dataset | Accuracy |
|---|---|---|
| Single decision tree (this repo) | [dataset] | [x.xx] |
| Random forest (this repo, [n] trees) | [dataset] | [x.xx] |
| scikit-learn RandomForestClassifier (reference) | [dataset] | [x.xx] |
-->

*Add a short results table comparing a single tree, the forest and a scikit-learn reference on the same data. It is the quickest way to show the implementation is correct.*

---

## 🔭 Possible Extensions

- Out-of-bag (OOB) error estimation as a free validation score
- Feature importance from accumulated impurity reduction
- Configurable depth, minimum-samples and number-of-features hyperparameters
- Unit tests that check split scoring and tie-breaking behavior
- Benchmark against scikit-learn on public datasets

---

## 🏷️ Keywords

`random-forest` · `decision-tree` · `ensemble-learning` · `bagging` · `bootstrap-aggregating` · `gini-impurity` · `machine-learning-from-scratch` · `classification` · `python`

---

## 👤 Author

**Utkarsh Mishra** · AI Engineer · M.Sc. Statistics
[LinkedIn](https://www.linkedin.com/in/utkarsh-mishra-1aa340227) · [GitHub](https://github.com/Utkarshmishra2k2)

*Built as part of my practice on [Deep-ML](https://www.deep-ml.com).*
