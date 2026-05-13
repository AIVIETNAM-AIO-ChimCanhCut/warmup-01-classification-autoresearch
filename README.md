# Auto Research — Customer Churn Classification

An experiment in autonomous machine learning research: an LLM iteratively searches for the best model configuration for customer churn binary classification, logging every experiment and building on prior results without human intervention.

## What this project does

The LLM runs a fully autonomous research loop on a customer churn dataset. Starting from a baseline model, it hypothesizes improvements, modifies `train.py`, commits, runs the training script, records results, and repeats — indefinitely until stopped. The goal is to maximize test F1 score while keeping the model as simple as possible.

## Results summary

After **39 experiments**, the research loop achieved a **perfect test F1 score of 1.0000**.

| Model | n_estimators | max_depth | learning_rate | Test F1 |
|---|---|---|---|---|
| HistGradientBoostingClassifier (baseline) | 300 | 6 | 0.05 | 0.9998 |
| XGBClassifier | 500 | 6 | 0.05 | 0.9999 |
| GradientBoostingClassifier | 300 | 5 | 0.05 | **1.0000** |
| GradientBoostingClassifier (simplified) | 50 | 2 | 0.9 | **1.0000** |

The final model uses sklearn's `GradientBoostingClassifier` with only 3 non-default hyperparameters:

```python
GradientBoostingClassifier(
    n_estimators=45,
    max_depth=2,
    learning_rate=0.9,
)
```

Key finding: exact gradient computation (sklearn GBT) outperforms histogram-based methods (HistGBT, XGBoost) on this dataset. The winning model is extremely compact — depth-2 trees at an aggressive learning rate converge to a perfect decision boundary in very few iterations.

## Project structure

```
.
├── train.py          # Model definition and training pipeline (modified by the LLM)
├── preprocess.py     # Fixed: data loading, train/test split, F1 evaluation (read-only)
├── results.tsv       # Tab-separated log of every experiment (commit, score, status, description)
├── runs.log          # Narrative reasoning log — hypothesis, change, result, takeaway per experiment
├── data/
│   └── customer_churn_train.csv   # Input dataset
├── program.md        # Full research protocol and loop instructions for the LLM
└── pyproject.toml    # Python dependencies
```

## Dataset

The dataset (`data/customer_churn_train.csv`) contains customer-level features for binary churn classification. Categorical features are label-encoded in `preprocess.py`:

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

Output:

```
===================================
       Model Performance Report
===================================
  Train F1 Score : 1.0000
  Test  F1 Score : 1.0000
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
