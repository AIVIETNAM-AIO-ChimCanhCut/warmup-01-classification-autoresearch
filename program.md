# autoresearch — customer churn

This is an experiment to have the LLM do its own research on customer churn classification.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `may3`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: Read these files for full context:
   - `README.md` — repository context.
   - `preprocess.py` — fixed constants, data loading, train/test split, and F1 evaluation. Do not modify.
   - `train.py` — the file you modify. Model class, preprocessing logic, and the training flow.
   - `results.tsv` — prior experiment outcomes (if it exists). Use this to understand what has already been tried and what the current best score is.
   - `runs.log` — prior experiment reasoning and takeaways (if it exists). Use this to avoid repeating failed ideas and to build on what worked.
4. **Verify data exists**: Check that `data/customer_churn_train.csv` exists. If not, tell the human to provide the dataset.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs for a **fixed time budget of 2 minutes** (wall clock time, excluding startup). Launch it as: `uv run train.py > run.log 2>&1`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. You may only change these three things:
  - The model class (architecture, algorithm, hyperparameters, ensembling, etc.)
  - `preprocess_dataframe` — dataframe-level transformations before the train/test split (e.g. encoding, feature creation)
  - `preprocess_data` — array-level transformations after the split (e.g. scaling, imputation) — make sure there is no data leakage
- Search the internet and read research papers to find techniques, architectures, or feature engineering ideas relevant to customer churn classification.

**What you CANNOT do:**
- Modify `preprocess.py`. It is read-only. It contains the fixed data loading (`load_raw_dataset`), train/test split (`split_data`), and evaluation (`calculate_f1_score`).
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. `calculate_f1_score` in `preprocess.py` is the ground truth metric.

**The goal is simple: get the highest test F1 score.** Everything in `train.py` is fair game: change the model, tune hyperparameters, engineer features in `preprocess_data`, try ensembles. The only constraint is that the code runs without crashing and finishes within the 2-minute time budget.

**Simplicity criterion**: All else being equal, simpler is better. A tiny improvement that adds ugly complexity is not worth it. Removing something and getting equal or better results is a great outcome. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude.

**The first run**: Your very first run should always be to establish the baseline, so run the training script as-is.

## Output format

Once the script finishes it prints a summary like this:

```
===================================
       Model Performance Report
===================================
  Train F1 Score : 0.9123
  Test  F1 Score : 0.8456
===================================
```

You can extract the key metric from the log file:

```
grep "Test  F1 Score" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 4 columns:

```
commit	test_f1	status	description
```

1. git commit hash (short, 7 chars)
2. test F1 score achieved (e.g. 0.845600) — use 0.000000 for crashes
3. status: `keep`, `discard`, or `crash`
4. short text description of what this experiment tried

Example:

```
commit	test_f1	status	description
a1b2c3d	0.845600	keep	baseline
b2c3d4e	0.861200	keep	switch to RandomForest with 200 estimators
c3d4e5f	0.839000	discard	add polynomial features (overfit)
d4e5f6g	0.000000	crash	XGBoost with wrong feature shape
```

## Iteration log

After each experiment, **append** an entry to `runs.log` (never overwrite — always append). This file is the running narrative of the session. Each entry must include:

1. **Experiment number** and the git commit hash.
2. **Reasoning**: why you tried this idea — what signal, research, or hypothesis motivated it.
3. **What changed**: a brief description of the `train.py` modification.
4. **Result**: train F1, test F1, status (`keep` / `discard` / `crash`).
5. **Takeaway**: one sentence on what this result tells you.

Example entry format:

```
--- Exp 3 | commit: c3d4e5f ---
Reasoning: Shallower trees (max_depth=4) should reduce overfitting observed in train/test gap.
Change: XGBoost max_depth 6→4, n_estimators 300→400, lr 0.1→0.03.
Result: train=0.9950 test=0.9986 → discard (worse than baseline 0.9999)
Takeaway: Deeper trees were not overfitting; reducing depth hurt discrimination.
```

Append using a shell heredoc or similar — do NOT read and rewrite the whole file.

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/may3`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on.
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit.
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context).
5. Read out the results: `grep "Test  F1 Score" run.log`.
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't fix it after a few attempts, give up.
7. Record the results in the TSV.
8. Append an entry to `runs.log` per the **Iteration log** format above.
9. If test F1 improved (higher), you "advance" the branch, keeping the git commit.
10. If test F1 is equal or worse, you `git reset` back to where you started.

**Timeout**: Each experiment should take ~2 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 5 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes, use your judgment: if it's something trivial (typo, missing import), fix it and re-run. If the idea is fundamentally broken, skip it, log `crash` in the TSV, and move on.

**NEVER STOP**: Once the experiment loop has begun (after initial setup), do NOT pause to ask the human if you should continue. The human might be away and expects you to continue working *indefinitely* until manually stopped. You are autonomous. If you run out of ideas, think harder — search the internet, read research papers on churn prediction, try different model families, feature engineering strategies, encoding schemes, or ensembles. The loop runs until the human interrupts you, period.
