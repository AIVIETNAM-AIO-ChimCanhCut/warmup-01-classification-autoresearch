# Auto Research — Customer Churn Classification

An experiment in autonomous machine learning research: an LLM iteratively searches for the best model configuration for customer churn binary classification, logging every experiment and building on prior results without human intervention.

## What this project does

The LLM runs a fully autonomous research loop on a customer churn dataset. Starting from a baseline model, it hypothesizes improvements, modifies `train.py`, commits, runs the training script, records results, and repeats — indefinitely until stopped. The goal is to maximize test F1 score while keeping the model as simple as possible.

## Results summary

### Session 1 (small dataset, 39 experiments) — perfect score

After **39 experiments** on the original small dataset, the research loop achieved a **perfect test F1 score of 1.0000**.

| Model | n_estimators | max_depth | learning_rate | Test F1 |
|---|---|---|---|---|
| HistGradientBoostingClassifier (baseline) | 300 | 6 | 0.05 | 0.9998 |
| XGBClassifier | 500 | 6 | 0.05 | 0.9999 |
| GradientBoostingClassifier | 300 | 5 | 0.05 | **1.0000** |
| GradientBoostingClassifier (simplified) | 50 | 2 | 0.9 | **1.0000** |

Key finding: exact gradient computation (sklearn GBT) outperforms histogram-based methods on the small dataset. The winning model used only 3 non-default hyperparameters and converged to a perfect decision boundary.

### Session 2 (505K-row dataset, 18 experiments) — best test F1: 0.9456

A new 505K-row dataset was introduced. The prior winning model (GBT n=50, depth=2, lr=0.9) dropped to 0.9206 — the larger, noisier dataset requires a different approach.

| Model | Config | Test F1 |
|---|---|---|
| LogisticRegression | baseline | 0.8416 |
| GradientBoostingClassifier | n=50, depth=2, lr=0.9 (prior winner) | 0.9206 |
| HistGradientBoostingClassifier | max_iter=500, depth=6, lr=0.05 | 0.9419 |
| HistGradientBoostingClassifier | max_iter=500, max_leaf_nodes=127, lr=0.05 | 0.9454 |
| **HistGradientBoostingClassifier** | **max_iter=300, max_leaf_nodes=127, lr=0.1** | **0.9456** |

The current best model:

```python
HistGradientBoostingClassifier(
    max_iter=300,
    max_depth=None,
    max_leaf_nodes=127,
    learning_rate=0.1,
)
```

Key findings from Session 2:
- **HistGBT dominates** on the large dataset; exact GBT and XGBoost are slower and worse.
- **Model converges at ~300 iterations** with lr=0.1; more iterations yield no gain.
- **Feature engineering is redundant** for gradient boosted trees — ratio features, target encoding, and polynomial interactions all failed to improve beyond the raw-feature baseline.
- **MLP with StandardScaler** underperforms HistGBT (0.9418 vs 0.9456) and shows slight overfitting.
- The **0.9456 ceiling** appears to be a data-level limit (train ≈ test throughout), suggesting irreducible noise near the Bayes error for this feature set.

## Project structure

```
.
├── train.py          # Model definition and training pipeline (modified by the LLM)
├── preprocess.py     # Fixed: data loading, train/test split, F1 evaluation (read-only)
├── results.tsv       # Tab-separated log of every experiment (commit, score, status, description)
├── runs.log          # Narrative reasoning log — hypothesis, change, result, takeaway per experiment
├── data/
│   └── customer_churn.csv         # Input dataset (505K rows)
├── program.md        # Full research protocol and loop instructions for the LLM
└── pyproject.toml    # Python dependencies
```

## Dataset

The dataset (`data/customer_churn.csv`) contains customer-level features for binary churn classification. Categorical features are label-encoded in `preprocess.py`:

- `Gender`: Male → 0, Female → 1
- `Subscription Type`: Basic → 0, Standard → 1, Premium → 2
- `Contract Length`: Monthly → 0, Quarterly → 1, Annual → 2
- `CustomerID` is dropped; rows with missing `Churn` labels are excluded.

The train/test split is 50/50 with `random_state=42` (fixed in `preprocess.py`).

## Setup

Requires Python 3.13+ and [uv](https://github.com/astral-sh/uv).

```bash
uv sync
```

## Running

```bash
uv run train.py
```

Output (Session 2 best):

```
===================================
       Model Performance Report
===================================
  Train F1 Score : 0.9462
  Test  F1 Score : 0.9456
===================================
```

## Running the autonomous research loop

The research loop is described in `program.md`. To start a new experiment session:

1. Create a branch: `git checkout -b autoresearch/<tag>`
2. Start Claude Code with the `program.md` protocol
3. The LLM will run experiments autonomously, committing and logging each result

Each experiment runs `uv run train.py > run.log 2>&1` within a 2-minute budget. Results are logged to `results.tsv` and reasoning to `runs.log`.

## Dependencies

| Package | Purpose |
|---|---|
| `scikit-learn` | GradientBoostingClassifier, train/test split, F1 metric |
| `xgboost` | Explored in early experiments |
| `pandas` | Data loading and preprocessing |
| `numpy` | Array operations |
| `matplotlib` | Available for visualization |
