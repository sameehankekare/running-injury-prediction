"""Athlete-grouped validation and rare-event metrics for runner injury events."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_models(random_state=42):
    """Return a majority baseline, regularized logistic model, shallow tree, and forest."""
    return {
        "majority_baseline": make_pipeline(
            SimpleImputer(strategy="median"),
            DummyClassifier(strategy="most_frequent"),
        ),
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=2000,
                random_state=random_state,
            ),
        ),
        "decision_tree": make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeClassifier(
                max_depth=3, min_samples_leaf=50, class_weight="balanced",
                random_state=random_state,
            ),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=20,
                class_weight="balanced_subsample", n_jobs=-1,
                random_state=random_state,
            ),
        ),
    }


def grouped_folds(X, y, groups, n_splits=5, random_state=42):
    """Return stratified folds with no athlete appearing in both sides."""
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    folds = list(splitter.split(X, y, groups))
    for fold_number, (train_idx, test_idx) in enumerate(folds, start=1):
        if y.iloc[train_idx].nunique() != 2 or y.iloc[test_idx].nunique() != 2:
            raise ValueError(
                f"Fold {fold_number} lacks one outcome class. Reduce n_splits or "
                "review positive-event coverage across athletes."
            )
        train_athletes = set(groups.iloc[train_idx])
        test_athletes = set(groups.iloc[test_idx])
        if train_athletes.intersection(test_athletes):
            raise RuntimeError("Athlete leakage detected between train and test fold.")
    return folds


def _estimated_athlete_weeks(groups, dates):
    """Estimate test exposure from each athlete's inclusive Date span.

    This is approximate: it assumes Date is a day index and that each athlete's
    first-to-last observed date represents time at risk; excluded/missing days
    are not individually represented in this dataset.
    """
    frame = pd.DataFrame({"athlete": groups.to_numpy(), "date": dates.to_numpy()})
    spans = frame.groupby("athlete")["date"].agg(lambda s: s.max() - s.min() + 1)
    return float(spans.sum() / 7.0)


def evaluate_models(
    X,
    y,
    groups,
    dates,
    output_dir=None,
    n_splits=5,
    threshold=0.5,
    random_state=42,
):
    """Compare models using repeated out-of-fold predictions on held-out athletes.

    Injury-event sensitivity equals recall over labeled injury events. The
    false-alert rate per athlete-week is an approximate operating metric derived
    from the inclusive Date span for each held-out athlete. Threshold 0.5 is a
    descriptive starting point, not an optimized operating threshold.

    Returns (summary, fold_results, fitted_models, folds).
    """
    folds = grouped_folds(X, y, groups, n_splits=n_splits, random_state=random_state)
    fitted = {name: [] for name in build_models(random_state)}
    records = []

    for fold_number, (train_idx, test_idx) in enumerate(folds, start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        g_test = groups.iloc[test_idx]
        d_test = dates.iloc[test_idx]
        athlete_weeks = _estimated_athlete_weeks(g_test, d_test)

        for name, model in build_models(random_state + fold_number).items():
            model.fit(X_train, y_train)
            fitted[name].append(model)
            probabilities = model.predict_proba(X_test)[:, 1]
            predictions = (probabilities >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(
                y_test, predictions, labels=[0, 1]
            ).ravel()
            records.append({
                "fold": fold_number,
                "model": name,
                "average_precision": float(average_precision_score(y_test, probabilities)),
                "roc_auc": float(roc_auc_score(y_test, probabilities)),
                "precision_at_threshold": float(
                    precision_score(y_test, predictions, zero_division=0)
                ),
                "injury_event_sensitivity": float(
                    recall_score(y_test, predictions, zero_division=0)
                ),
                "f1_at_threshold": float(
                    f1_score(y_test, predictions, zero_division=0)
                ),
                "true_negatives": int(tn),
                "false_alerts": int(fp),
                "missed_injury_events": int(fn),
                "detected_injury_events": int(tp),
                "false_alerts_per_athlete_week_approx": (
                    float(fp / athlete_weeks) if athlete_weeks > 0 else np.nan
                ),
                "test_athlete_weeks_approx": athlete_weeks,
                "test_rows": int(len(test_idx)),
                "test_athletes": int(groups.iloc[test_idx].nunique()),
                "test_injury_events": int(y_test.sum()),
                "test_prevalence": float(y_test.mean()),
                "threshold": float(threshold),
            })

    fold_results = pd.DataFrame(records)
    metrics = [
        "average_precision", "roc_auc", "precision_at_threshold",
        "injury_event_sensitivity", "f1_at_threshold",
        "false_alerts_per_athlete_week_approx", "test_prevalence",
    ]
    summary = fold_results.groupby("model")[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output_dir / "model_comparison.csv", index=False)
        fold_results.to_csv(output_dir / "model_cv_folds.csv", index=False)
        train_rows, test_rows = [], []
        for fold_number, (train_idx, test_idx) in enumerate(folds, start=1):
            train_rows.extend({"fold": fold_number, "row_index": i} for i in train_idx)
            test_rows.extend({"fold": fold_number, "row_index": i} for i in test_idx)
        pd.DataFrame(train_rows).to_csv(output_dir / "train_indices.csv", index=False)
        pd.DataFrame(test_rows).to_csv(output_dir / "test_indices.csv", index=False)
    return summary, fold_results, fitted, folds


def cross_validated_permutation_importance(
    X, y, fitted_models, folds, model_name="logistic_regression",
    repeats=5, random_state=42,
):
    """Average held-out permutation importance over athlete-grouped folds."""
    fold_scores = []
    for fold_number, ((_, test_idx), model) in enumerate(
        zip(folds, fitted_models[model_name]), start=1
    ):
        result = permutation_importance(
            model,
            X.iloc[test_idx],
            y.iloc[test_idx],
            scoring="average_precision",
            n_repeats=repeats,
            random_state=random_state + fold_number,
            n_jobs=-1,
        )
        fold_scores.append(pd.DataFrame({
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "importance_std_within_fold": result.importances_std,
            "fold": fold_number,
        }))
    values = pd.concat(fold_scores, ignore_index=True)
    result = values.groupby("feature")["importance_mean"].agg(
        importance_mean="mean", importance_std_across_folds="std"
    ).reset_index()
    return result.sort_values("importance_mean", ascending=False)
