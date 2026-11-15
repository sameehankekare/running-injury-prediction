"""Loading and basic validation for the public daily runner dataset."""
from pathlib import Path
import pandas as pd

ATHLETE_COL = "Athlete ID"
DATE_COL = "Date"
TARGET_COL = "injury"


def default_data_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "raw" / "day_approach_maskedID_timeseries.csv"


def load_data(path=None) -> pd.DataFrame:
    """Load the immutable raw CSV and enforce the expected identifier/label fields."""
    path = Path(path) if path is not None else default_data_path()
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Place the CSV in data/raw/.")
    df = pd.read_csv(path)
    required = {ATHLETE_COL, DATE_COL, TARGET_COL}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if df[[ATHLETE_COL, DATE_COL, TARGET_COL]].isna().any().any():
        raise ValueError("Athlete ID, Date, and injury must not be missing.")
    labels = set(pd.to_numeric(df[TARGET_COL], errors="coerce").dropna().unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Expected binary injury labels 0/1; found {sorted(labels)}")
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    df[ATHLETE_COL] = df[ATHLETE_COL].astype(int)
    df[DATE_COL] = pd.to_numeric(df[DATE_COL], errors="raise")
    return df.sort_values([ATHLETE_COL, DATE_COL]).reset_index(drop=True)


def schema_report(df: pd.DataFrame) -> dict:
    """Return compact data-quality facts for notebooks and reports."""
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "athletes": int(df[ATHLETE_COL].nunique()),
        "positive_rows": int(df[TARGET_COL].sum()),
        "positive_rate": float(df[TARGET_COL].mean()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "date_min": float(df[DATE_COL].min()),
        "date_max": float(df[DATE_COL].max()),
    }
