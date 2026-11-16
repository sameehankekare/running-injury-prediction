# Runner Injury Prediction (Research Project)

A reproducible exploratory and machine-learning project using the daily-approach runner dataset. It compares compact and seven-slot feature sets, weighted and unweighted logistic/tree/forest models, and an always-negative baseline with nested athlete-grouped validation.

## Project layout

```text
running-injury-prediction/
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

## Outcome definition and prediction timing

The `injury` field is an **injury-event-day label**, not a multi-day current-injury status. In the source study, injury labels identify a scheduled training session interrupted or skipped because of injury. Injury flags within three weeks were treated as the same injury and removed; healthy examples were selected using injury-free periods around the event. This is a training-log outcome, not a clinically adjudicated diagnosis. The paper's daily approach describes the predictors as training from the **seven days before the event day**. The present model therefore estimates whether an event-day row is injury-labeled from its preceding seven-day training history; it does not create a next-seven-days target. See the [original paper](https://doi.org/10.1123/ijspp.2020-0518) and [DataverseNL record](https://doi.org/10.34894/UWU9PV).

The data contains 42,766 rows, 73 columns, 74 athletes, and 583 injury-event rows. A row-wise random split would leak athlete-specific and overlapping-window information, so evaluation uses five-fold stratified cross-validation grouped by athlete. Each fold holds out entire runners and reports out-of-fold metrics. This estimates generalization to unseen runners, not future periods for known runners.

## Feature handling

The daily CSV contains seven repeated groups of ten fields. Two predictors are compared: `aggregated_summary`, which builds compact totals/shares/perception summaries, and `seven_day_slots`, which retains all 70 fields separately by source suffix. The latter preserves slot-specific signal but does not assign oldest/newest meaning to the suffixes. Neither set includes `Athlete ID`, `Date`, or `injury` as predictors. For the three perceived fields, `-0.01` is treated as a no-response sentinel and converted to missing before model-fold imputation. Confirm this codebook interpretation before relying on those features. Zeros in training totals remain numeric values.

The implementation does not create acute:chronic workload ratios or directional slot trends because the feature-slot chronology and denominators have not been fully verified. The existing hard-running share is included in the compact set with zero-mileage rows left missing.

## Model selection and thresholds

Outer evaluation uses five-fold stratified cross-validation grouped by athlete. Within each outer-training partition, an inner athlete-grouped split selects the highest-precision threshold that attains at least 50% injury-event recall. This threshold is then applied once to that outer fold's held-out athletes. The 50% target is a transparent project setting, not a clinical standard. Weighted and unweighted model variants are compared under identical folds and threshold rules; the majority baseline remains all-negative. Average precision is the primary ranking metric, while thresholded metrics describe the alert trade-off.

## Outputs

Running the notebooks writes only derived artifacts:

- `figures/label_balance.png` and `figures/training_distributions.png`
- `data/processed/engineered_features.csv` and `data/processed/seven_day_slot_features.csv`
- `results/model_comparison.csv` (mean and standard deviation across folds), `results/model_cv_folds.csv`, grouped train/test row indices, and cross-validated permutation-importance files for both feature sets

The raw CSV is read-only from the project code and is never overwritten.

## Limitations and next steps

1. Confirm that the distributed CSV version preserves the source paper's seven-day slot order and that `Date` increments in days. The slot-preserving feature set relies on stable source-column positions but does not interpret which suffix is oldest/newest.
2. The injury event is a training-log flag, not a clinical diagnosis. Follow-up in the source paper filtered repeat injury flags within three weeks; event sensitivity is recall over these retained positive event rows.
3. Confirm `-0.01` is a missing-response sentinel before relying on perception features; check whether other values encode unavailable data.
4. The positive class is about 1.36% of rows, so accuracy is uninformative. Average precision is the primary ranking metric. Thresholded metrics use a recall-constrained threshold selected only from validation athletes; the 50% recall target is not clinically validated.
5. The approximate false-alerts-per-athlete-week metric estimates exposure from the first-to-last `Date` per test runner. It may be biased if observations are missing or follow-up is discontinuous; report fold-level values and interpret cautiously.
6. Comparing many model/feature variants on the same grouped folds can favor the apparent winner. Treat these as exploratory comparisons; evaluate a chosen final pipeline on an untouched athlete holdout or with fully nested model selection. Results are predictive associations, not causal findings or medical recommendations.
