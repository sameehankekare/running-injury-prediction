"""Leakage-conscious grouped model comparison for the runner dataset."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def split_by_athlete(X, y, groups, test_size=0.20, random_state=42):
    """Create a deterministic athlete-held-out split; fail if either side lacks a class."""
    splitter = GroupShuffleSplit(n_splits=100, test_size=test_size, random_state=random_state)
    for train_idx, test_idx in splitter.split(X, y, groups):
        if y.iloc[train_idx].nunique() == 2 and y.iloc[test_idx].nunique() == 2:
            return train_idx, test_idx
    raise ValueError("Could not find an athlete-held-out split containing both classes. Review event counts or use grouped cross-validation.")


def build_models(random_state=42):
    """Return a majority baseline, regularized logistic model, shallow tree, and forest."""
    return {
        "majority_baseline": make_pipeline(SimpleImputer(strategy="median"), DummyClassifier(strategy="most_frequent")),
        "logistic_regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=random_state)),
        "decision_tree": make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, class_weight="balanced", random_state=random_state)),
        "random_forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=300, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=-1, random_state=random_state)),
    }


def _safe_auc(metric, y, p):
    try:
        return float(metric(y, p))
    except ValueError:
        return float("nan")


def evaluate_models(X, y, groups, output_dir=None, test_size=0.20, random_state=42):
    """Fit models on athlete-disjoint training data and report held-out metrics.

    Threshold-dependent metrics use 0.5 for a transparent first comparison;
    select operational thresholds on validation data in any follow-up analysis.
    """
    train_idx, test_idx = split_by_athlete(X, y, groups, test_size, random_state)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    fitted, rows = {}, []
    for name, model in build_models(random_state).items():
        model.fit(X_train, y_train)
        fitted[name] = model
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else pred.astype(float)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append({
            "model": name,
            "average_precision": _safe_auc(average_precision_score, y_test, proba),
            "roc_auc": _safe_auc(roc_auc_score, y_test, proba),
            "precision_at_0_5": float(precision_score(y_test, pred, zero_division=0)),
            "recall_at_0_5": float(recall_score(y_test, pred, zero_division=0)),
            "f1_at_0_5": float(f1_score(y_test, pred, zero_division=0)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "test_rows": int(len(test_idx)),
            "test_athletes": int(groups.iloc[test_idx].nunique()),
            "test_positive_rows": int(y_test.sum()),
            "threshold": 0.5,
        })
    results = pd.DataFrame(rows)
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_dir / "model_comparison.csv", index=False)
        pd.DataFrame({"train_index": train_idx}).to_csv(output_dir / "train_indices.csv", index=False)
        pd.DataFrame({"test_index": test_idx}).to_csv(output_dir / "test_indices.csv", index=False)
    return results, fitted, (X_train, X_test, y_train, y_test, train_idx, test_idx)


def heldout_permutation_importance(model, X_test, y_test, repeats=20, random_state=42):
    """Calculate test-set permutation importance using average precision."""
    result = permutation_importance(model, X_test, y_test, scoring="average_precision", n_repeats=repeats, random_state=random_state, n_jobs=-1)
    return pd.DataFrame({"feature": X_test.columns, "importance_mean": result.importances_mean, "importance_std": result.importances_std}).sort_values("importance_mean", ascending=False)
