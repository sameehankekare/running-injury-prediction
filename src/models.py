"""Grouped validation, threshold selection, and rare-event metrics."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score,
    precision_recall_curve, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_models(random_state=42):
    """Return baseline plus weighted/unweighted versions of each model family."""
    models = {
        "majority_baseline": make_pipeline(
            SimpleImputer(strategy="median"),
            DummyClassifier(strategy="most_frequent"),
        ),
    }
    for weight_name, class_weight in (("balanced", "balanced"), ("unweighted", None)):
        models[f"logistic_{weight_name}"] = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(
                C=1.0, class_weight=class_weight, max_iter=2000,
                random_state=random_state,
            ),
        )
        models[f"decision_tree_{weight_name}"] = make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeClassifier(
                max_depth=3, min_samples_leaf=50, class_weight=class_weight,
                random_state=random_state,
            ),
        )
        forest_weight = "balanced_subsample" if weight_name == "balanced" else None
        models[f"random_forest_{weight_name}"] = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=200, min_samples_leaf=20,
                class_weight=forest_weight, n_jobs=-1,
                random_state=random_state,
            ),
        )
    return models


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
        if set(groups.iloc[train_idx]).intersection(set(groups.iloc[test_idx])):
            raise RuntimeError("Athlete leakage detected between train and test fold.")
    return folds


def grouped_inner_split(X, y, groups, n_splits=4, random_state=42):
    """Split outer-training data into an athlete-disjoint fit/threshold set."""
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    for fit_rel, validation_rel in splitter.split(X, y, groups):
        if y.iloc[fit_rel].nunique() == 2 and y.iloc[validation_rel].nunique() == 2:
            if set(groups.iloc[fit_rel]).intersection(set(groups.iloc[validation_rel])):
                raise RuntimeError("Athlete leakage detected in threshold validation split.")
            return fit_rel, validation_rel
    raise ValueError("Could not form an inner athlete-grouped validation split with both classes.")


def select_threshold_for_recall(y_validation, probabilities, target_recall=0.50):
    """Choose highest precision, then highest threshold, meeting target recall."""
    y_validation = np.asarray(y_validation, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y_validation, probabilities)
    # precision/recall have one extra terminal point; thresholds align to [1:].
    feasible = np.flatnonzero(recall[1:] + 1e-12 >= target_recall)
    if not len(feasible):
        return 0.0, 1.0, 0.0
    best_precision = np.max(precision[feasible + 1])
    best = feasible[precision[feasible + 1] == best_precision]
    # Highest threshold among equal-precision candidates yields the fewest alerts.
    best_index = best[np.argmax(thresholds[best])]
    return (
        float(thresholds[best_index]),
        float(precision[best_index + 1]),
        float(recall[best_index + 1]),
    )


def _estimated_athlete_weeks(groups, dates):
    """Approximate exposure from inclusive first-to-last Date spans per athlete."""
    frame = pd.DataFrame({"athlete": groups.to_numpy(), "date": dates.to_numpy()})
    spans = frame.groupby("athlete")["date"].agg(lambda s: s.max() - s.min() + 1)
    return float(spans.sum() / 7.0)


def evaluate_models(
    X, y, groups, dates, output_dir=None, n_splits=5,
    target_recall=0.50, random_state=42, feature_set="aggregated_summary",
    folds=None,
):
    """Nested athlete-grouped evaluation with validation-only thresholds.

    Outer folds estimate generalization to unseen athletes. For each trained
    model, an inner athlete-grouped validation split selects the highest-
    precision threshold that reaches target_recall. The outer test fold is
    scored once at that threshold. The majority baseline remains all-negative.
    """
    if folds is None:
        folds = grouped_folds(X, y, groups, n_splits, random_state)
    fitted = {name: [] for name in build_models(random_state)}
    records = []

    for fold_number, (train_idx, test_idx) in enumerate(folds, start=1):
        outer_train_groups = groups.iloc[train_idx].reset_index(drop=True)
        outer_train_y = y.iloc[train_idx].reset_index(drop=True)
        fit_rel, validation_rel = grouped_inner_split(
            X.iloc[train_idx].reset_index(drop=True),
            outer_train_y,
            outer_train_groups,
            random_state=random_state + fold_number,
        )
        fit_idx = train_idx[fit_rel]
        validation_idx = train_idx[validation_rel]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        athlete_weeks = _estimated_athlete_weeks(groups.iloc[test_idx], dates.iloc[test_idx])

        for model_number, (name, outer_model) in enumerate(
            build_models(random_state + fold_number).items()
        ):
            if name == "majority_baseline":
                threshold = 0.5
                validation_precision = np.nan
                validation_recall = np.nan
                threshold_source = "fixed_all_negative_baseline"
            else:
                validation_model = build_models(random_state + fold_number)[name]
                validation_model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
                validation_probabilities = validation_model.predict_proba(
                    X.iloc[validation_idx]
                )[:, 1]
                threshold, validation_precision, validation_recall = select_threshold_for_recall(
                    y.iloc[validation_idx], validation_probabilities,
                    target_recall=target_recall,
                )
                threshold_source = "inner_athlete_grouped_validation"

            outer_model.fit(X.iloc[train_idx], y.iloc[train_idx])
            fitted[name].append(outer_model)
            probabilities = outer_model.predict_proba(X_test)[:, 1]
            predictions = (probabilities >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
            records.append({
                "feature_set": feature_set,
                "fold": fold_number,
                "model": name,
                "threshold_source": threshold_source,
                "threshold": float(threshold),
                "target_validation_recall": float(target_recall),
                "validation_precision": validation_precision,
                "validation_recall": validation_recall,
                "average_precision": float(average_precision_score(y_test, probabilities)),
                "roc_auc": float(roc_auc_score(y_test, probabilities)),
                "precision": float(precision_score(y_test, predictions, zero_division=0)),
                "injury_event_sensitivity": float(recall_score(y_test, predictions, zero_division=0)),
                "f1": float(f1_score(y_test, predictions, zero_division=0)),
                "true_negatives": int(tn),
                "false_alerts": int(fp),
                "missed_injury_events": int(fn),
                "detected_injury_events": int(tp),
                "false_alerts_per_athlete_week_approx": float(fp / athlete_weeks) if athlete_weeks > 0 else np.nan,
                "test_athlete_weeks_approx": athlete_weeks,
                "test_rows": int(len(test_idx)),
                "test_athletes": int(groups.iloc[test_idx].nunique()),
                "test_injury_events": int(y_test.sum()),
                "test_prevalence": float(y_test.mean()),
            })

    fold_results = pd.DataFrame(records)
    metric_cols = [
        "threshold", "average_precision", "roc_auc", "precision",
        "injury_event_sensitivity", "f1",
        "false_alerts_per_athlete_week_approx", "test_prevalence",
    ]
    summary = fold_results.groupby(["feature_set", "model"])[metric_cols].agg(["mean", "std"])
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
    X, y, fitted_models, folds, model_name="logistic_balanced",
    repeats=3, random_state=42,
):
    """Average held-out permutation importance over athlete-grouped folds."""
    fold_scores = []
    for fold_number, ((_, test_idx), model) in enumerate(
        zip(folds, fitted_models[model_name]), start=1
    ):
        result = permutation_importance(
            model, X.iloc[test_idx], y.iloc[test_idx],
            scoring="average_precision", n_repeats=repeats,
            random_state=random_state + fold_number, n_jobs=-1,
        )
        fold_scores.append(pd.DataFrame({
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "fold": fold_number,
        }))
    values = pd.concat(fold_scores, ignore_index=True)
    result = values.groupby("feature")["importance_mean"].agg(
        importance_mean="mean", importance_std_across_folds="std"
    ).reset_index()
    return result.sort_values("importance_mean", ascending=False)
