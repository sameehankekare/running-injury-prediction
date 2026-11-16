"""Conservative aggregation of the seven daily slots in the daily-approach CSV.

Slot suffixes are intentionally treated as an unordered seven-day window until
its direction and exact alignment have been verified against dataset metadata.
"""
import re
import numpy as np
import pandas as pd
from .data_cleaning import ATHLETE_COL, DATE_COL, TARGET_COL

SLOT_BASES = [
    "nr. sessions", "total km", "km Z3-4", "km Z5-T1-T2", "km sprinting",
    "strength training", "hours alternative", "perceived exertion",
    "perceived trainingSuccess", "perceived recovery",
]
PERCEPTION_BASES = {"perceived exertion", "perceived trainingSuccess", "perceived recovery"}
SENTINEL = -0.01  # In this file, subjective fields use -0.01 on no-response/rest days.


def _slot_column(columns, base: str, slot: int):
    name = base if slot == 0 else f"{base}.{slot}"
    return name if name in columns else None


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate seven input slots into one row of interpretable predictors.

    Does not use Athlete ID, Date, or injury as predictors. It preserves the
    original row index, so outputs can be aligned with labels and groups.
    """
    cols = set(df.columns)
    out = pd.DataFrame(index=df.index)
    for base in SLOT_BASES:
        names = [_slot_column(cols, base, i) for i in range(7)]
        names = [n for n in names if n is not None]
        if not names:
            continue
        values = df[names].apply(pd.to_numeric, errors="coerce")
        if base in PERCEPTION_BASES:
            values = values.mask(values == SENTINEL)
            out[f"window_mean_{base.replace(' ', '_')}"] = values.mean(axis=1)
            out[f"window_min_{base.replace(' ', '_')}"] = values.min(axis=1)
            out[f"window_max_{base.replace(' ', '_')}"] = values.max(axis=1)
        elif base == "total km":
            out["window_total_km"] = values.sum(axis=1)
            out["window_mean_daily_km"] = values.mean(axis=1)
            out["window_sd_daily_km"] = values.std(axis=1, ddof=0)
            out["window_running_days"] = (values > 0).sum(axis=1)
        else:
            key = re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_")
            out[f"window_sum_{key}"] = values.sum(axis=1)
            out[f"window_mean_{key}"] = values.mean(axis=1)
    if "window_total_km" in out and "window_sum_km_z5_t1_t2" in out:
        out["window_hard_km_share"] = (
            out["window_sum_km_z5_t1_t2"] / out["window_total_km"].replace(0, np.nan)
        )
    return out.replace([np.inf, -np.inf], np.nan)


def make_analysis_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return engineered X, injury-event-day label y, and athlete grouping vector."""
    X = build_features(df)
    if X.empty:
        raise ValueError("No recognized daily feature columns were found.")
    y = df[TARGET_COL].astype(int).rename(TARGET_COL)
    groups = df[ATHLETE_COL].rename(ATHLETE_COL)
    return X, y, groups


def build_ordered_slot_features(df: pd.DataFrame) -> pd.DataFrame:
    """Preserve all 70 daily values as separate predictors.

    Slot names retain the source column suffix order (`slot_0` through
    `slot_6`) without assigning an unverified oldest/newest interpretation.
    Perceived-value sentinel -0.01 is converted to missing.
    """
    cols = set(df.columns)
    out = pd.DataFrame(index=df.index)
    for slot in range(7):
        for base in SLOT_BASES:
            name = _slot_column(cols, base, slot)
            if name is None:
                continue
            value = pd.to_numeric(df[name], errors="coerce")
            if base in PERCEPTION_BASES:
                value = value.mask(value == SENTINEL)
            key = re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_")
            out[f"slot_{slot}__{key}"] = value
    if out.empty:
        raise ValueError("No recognized daily feature columns were found.")
    return out.replace([np.inf, -np.inf], np.nan)


def build_feature_sets(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build planned compact-summary and seven-slot feature variants."""
    return {
        "aggregated_summary": build_features(df),
        "seven_day_slots": build_ordered_slot_features(df),
    }


def make_feature_set_tables(df: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.Series, pd.Series]:
    """Return planned feature-set variants plus aligned injury labels/groups."""
    feature_sets = build_feature_sets(df)
    y = df[TARGET_COL].astype(int).rename(TARGET_COL)
    groups = df[ATHLETE_COL].rename(ATHLETE_COL)
    return feature_sets, y, groups
