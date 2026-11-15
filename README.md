# Runner Injury Prediction (Research Project)

A reproducible exploratory and machine-learning project using the daily-approach runner dataset. It compares an always-negative baseline, regularized logistic regression, a shallow decision tree, and a random forest while holding athletes out of the test set.

## Project layout

```text
runner-injury-ml/
├── data/
│   ├── raw/                 # Original CSV; keep unchanged
│   └── processed/           # Derived feature table (generated)
├── figures/                 # EDA plots (generated)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling.ipynb
├── results/                 # Metrics and split indices (generated)
├── src/
│   ├── data_cleaning.py
│   ├── features.py
│   └── models.py
└── requirements.txt
```

## Setup

From this folder, create/activate a virtual environment, then run:

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Open notebooks in numeric order. They use paths relative to the repository, so no user-specific absolute paths are required. The raw CSV expected by the code is `data/raw/day_approach_maskedID_timeseries.csv`.

## What the current implementation predicts

The available `injury` column is used as a **current row label**. This implementation does not construct a future injury-onset target because the CSV alone does not establish the exact label timing, injury-episode boundaries, or recovery period. Treat current-label metrics as exploratory until dataset documentation confirms that all seven feature slots precede the labeled observation. Do not describe the result as a forecast of future injury without that confirmation and a separately constructed future target.

The data contains 42,766 rows, 73 columns, 74 athletes, and 583 injury-positive rows. There are many repeated observations per athlete and positive labels cluster in episodes. A row-wise random split would leak athlete-specific and adjacent-window information, so model evaluation holds out whole athletes. The resulting estimate addresses generalization to unseen runners, not future periods for runners already seen by the model.

## Feature handling

The daily CSV contains seven repeated groups of ten fields. The code aggregates them into a compact row-level feature set without assuming suffix order. It removes `Athlete ID`, `Date`, and `injury` from predictors. For the three perceived fields, `-0.01` is treated as a no-response sentinel and converted to missing before window averages/minima/maxima are calculated. Confirm this codebook interpretation before relying on those features. Zeros in training totals remain true numeric values.

The code deliberately does not create acute:chronic workload ratios or label-derived features. Any derived target or feature requires clear timing and denominator definitions first.

## Outputs

Running the notebooks writes only derived artifacts:

- `figures/label_balance.png`, `figures/athlete_positive_rate.png`, and `figures/training_distributions.png`
- `data/processed/engineered_features.csv`
- `results/model_comparison.csv`, plus saved train/test row indices and permutation importance

The raw CSV is read-only from the project code and is never overwritten.

## Limitations and next steps

1. Confirm the exact meaning of `Date`, ordering of the seven slots, and prediction-time alignment from the dataset documentation.
2. Confirm injury-label meaning, episode onset and end, and whether this label represents current status or onset.
3. Confirm `-0.01` is a missing-response sentinel and check whether other values encode unavailable data.
4. The positive class is about 1.36% of rows, so accuracy is uninformative. Average precision is the primary ranking metric; precision/recall/F1 at 0.5 are descriptive and are not a clinically selected threshold.
5. Rows within athlete and injury episodes are correlated. Current row-level evaluation does not replace episode-level sensitivity or false-alert-rate evaluation for an early-warning use case.
6. Results are exploratory and predictive associations are not causal findings or medical recommendations.
