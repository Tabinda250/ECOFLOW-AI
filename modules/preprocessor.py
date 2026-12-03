"""
modules/preprocessor.py
EcoFlow AI — leakage-free data cleaning, feature engineering, and temporal validation split
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, List, Dict, Any


FEATURE_COLS = [
    "day_of_week_num",
    "month_num",
    "is_weekend",
    "location_encoded",
    "lag_1",
    "lag_7",
    "rolling_7_mean",
]


def _normalize_raw_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Standardize date/location/waste columns, drop invalid dates or blank locations,
    treat negative waste values as NaN, and deduplicate (date, location) rows.
    """
    work = df.copy()
    initial_rows = len(work)

    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    invalid_dates = int(work["date"].isna().sum())
    work = work.dropna(subset=["date"])

    if "location" in work.columns:
        work["location"] = work["location"].astype(str).str.strip()
        invalid_locs_mask = work["location"].isin(["", "nan", "None", "NaN"])
        invalid_locs = int(invalid_locs_mask.sum())
        work = work[~invalid_locs_mask]
    else:
        invalid_locs = 0

    if "waste_quantity_kg" in work.columns:
        work["waste_quantity_kg"] = pd.to_numeric(work["waste_quantity_kg"], errors="coerce")
        neg_mask = work["waste_quantity_kg"] < 0
        negative_values = int(neg_mask.sum())
        work.loc[neg_mask, "waste_quantity_kg"] = np.nan
    else:
        negative_values = 0

    duplicates_removed = 0
    if "location" in work.columns and not work.empty:
        before_dedup = len(work)
        agg_spec: Dict[str, Any] = {}
        for col in work.columns:
            if col in ("date", "location"):
                continue
            if col == "waste_quantity_kg":
                agg_spec[col] = "mean"
            else:
                agg_spec[col] = "first"
        work = (
            work.sort_values(["location", "date"])
            .groupby(["date", "location"], as_index=False)
            .agg(agg_spec)
        )
        duplicates_removed = before_dedup - len(work)

    work = work.sort_values(["location", "date"] if "location" in work.columns else ["date"]).reset_index(drop=True)
    stats = {
        "initial_rows": initial_rows,
        "invalid_dates_dropped": invalid_dates,
        "invalid_locations_dropped": invalid_locs,
        "negative_values_nullified": negative_values,
        "duplicates_merged": duplicates_removed,
    }
    return work, stats


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standalone dataset cleaning for display/export in Dataset Management:
    - Parses dates and drops invalid dates/blank locations
    - Merges duplicate (date, location) entries
    - Imputes missing/negative waste_quantity_kg with per-location median
    - Removes extreme statistical outliers (> 3 * IQR from Q1/Q3) per location
    """
    work, _ = _normalize_raw_dataframe(df)
    if work.empty:
        return work

    if "waste_quantity_kg" in work.columns:
        if "location" in work.columns:
            loc_medians = work.groupby("location")["waste_quantity_kg"].transform("median")
            work["waste_quantity_kg"] = work["waste_quantity_kg"].fillna(loc_medians)

        global_median = work["waste_quantity_kg"].median()
        work["waste_quantity_kg"] = work["waste_quantity_kg"].fillna(
            float(global_median) if pd.notna(global_median) else 10.0
        )

        if "location" in work.columns:
            valid_dfs = []
            for _, grp in work.groupby("location"):
                if len(grp) >= 4:
                    q1 = grp["waste_quantity_kg"].quantile(0.25)
                    q3 = grp["waste_quantity_kg"].quantile(0.75)
                    iqr = q3 - q1
                    lower = max(0.0, q1 - 3.0 * iqr)
                    upper = q3 + 3.0 * iqr
                    mask = (grp["waste_quantity_kg"] >= lower) & (grp["waste_quantity_kg"] <= upper)
                    valid_dfs.append(grp[mask])
                else:
                    valid_dfs.append(grp)
            if valid_dfs:
                work = pd.concat(valid_dfs, ignore_index=True)

    return work.sort_values(["location", "date"] if "location" in work.columns else ["date"]).reset_index(drop=True)


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add chronological calendar and lag features per location:
    - day_of_week_num (0=Mon .. 6=Sun)
    - month_num (1-12)
    - is_weekend (0/1)
    - lag_1 : previous recorded day's waste for same location
    - lag_7 : waste recorded 7 steps earlier for same location
    - rolling_7_mean : trailing 7-day rolling mean (strictly excluding current row)
    """
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"]).sort_values(["location", "date"]).reset_index(drop=True)

    work["day_of_week_num"] = work["date"].dt.dayofweek
    work["month_num"] = work["date"].dt.month
    work["is_weekend"] = (work["date"].dt.dayofweek >= 5).astype(int)

    work["lag_1"] = work.groupby("location")["waste_quantity_kg"].shift(1)
    work["lag_7"] = work.groupby("location")["waste_quantity_kg"].shift(7)
    work["rolling_7_mean"] = work.groupby("location")["waste_quantity_kg"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )

    fallback_mean = float(work["waste_quantity_kg"].mean()) if pd.notna(work["waste_quantity_kg"].mean()) else 10.0
    work["rolling_7_mean"] = work["rolling_7_mean"].fillna(fallback_mean)
    work["lag_1"] = work["lag_1"].fillna(work["rolling_7_mean"]).fillna(fallback_mean)
    work["lag_7"] = work["lag_7"].fillna(work["rolling_7_mean"]).fillna(fallback_mean)

    return work


def encode_locations(
    df: pd.DataFrame,
    encoder: Optional[Any] = None,
) -> Tuple[pd.DataFrame, Any]:
    """
    Label-encode the 'location' column safely.
    If encoder is provided, unknown locations map cleanly to -1 (handled safely without crash).
    """
    from sklearn.preprocessing import LabelEncoder

    work = df.copy()
    if encoder is None:
        encoder = LabelEncoder()
        work["location_encoded"] = encoder.fit_transform(work["location"].astype(str))
    else:
        class_to_id = {cls: idx for idx, cls in enumerate(encoder.classes_)}
        work["location_encoded"] = work["location"].astype(str).map(lambda x: class_to_id.get(x, -1)).astype(int)
    return work, encoder


def train_test_split_temporal(
    df: pd.DataFrame,
    test_ratio: float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str], Any, Dict[str, Any]]:
    """
    Strict Leakage-Free Chronological Validation Pipeline:
    1. Normalizes dates, blank locations, negative quantities, and duplicate (date, location) records.
    2. Splits raw records chronologically by calendar date (train strictly < cutoff_date, test >= cutoff_date).
    3. Fits missing-value medians, global statistics, and IQR outlier bounds EXCLUSIVELY on the training period.
    4. Cleans training records using training-only parameters; drops missing ground-truth targets from test period
       (never invents fake ground truth in the test evaluation set).
    5. Fits LabelEncoder EXCLUSIVELY on training locations (maps unknown test locations safely to -1).
    6. Computes training lags strictly within training history.
    7. Provides both:
       - `train_history_by_location` + `test_eval_df` for true recursive multi-day forecasting (zero future actuals)
       - `X_test` 1-step-ahead walk-forward features (strictly using prior observations < date t)

    Returns (X_train, X_test_walkforward, y_train, y_test, feature_cols, encoder, metadata).
    """
    work, norm_stats = _normalize_raw_dataframe(df)

    if work.empty:
        raise ValueError("Dataset contains no valid rows after date/location normalization.")

    unique_dates = sorted(work["date"].unique())
    if len(unique_dates) < 5:
        raise ValueError(
            f"Insufficient date span for temporal validation ({len(unique_dates)} unique days; minimum 5 required)."
        )

    cutoff_idx = max(1, min(len(unique_dates) - 1, int(len(unique_dates) * (1.0 - test_ratio))))
    cutoff_date = unique_dates[cutoff_idx]

    # Step 1: Chronological Partition BEFORE fitting any preprocessing parameters
    train_raw = work[work["date"] < cutoff_date].copy()
    test_raw = work[work["date"] >= cutoff_date].copy()

    if train_raw.empty or test_raw.empty:
        raise ValueError("Temporal partition produced an empty train or test window. Adjust test split ratio.")

    # Step 2: Fit imputation & outlier parameters EXCLUSIVELY on training data
    train_loc_medians = train_raw.groupby("location")["waste_quantity_kg"].median().dropna().to_dict()
    raw_global_med = train_raw["waste_quantity_kg"].median()
    train_global_median = float(raw_global_med) if pd.notna(raw_global_med) else 10.0

    train_iqr_bounds: Dict[str, Tuple[float, float]] = {}
    for loc, grp in train_raw.groupby("location"):
        vals = grp["waste_quantity_kg"].dropna()
        if len(vals) >= 4:
            q1 = float(vals.quantile(0.25))
            q3 = float(vals.quantile(0.75))
            iqr = q3 - q1
            train_iqr_bounds[loc] = (max(0.0, q1 - 3.0 * iqr), q3 + 3.0 * iqr)

    # Step 3: Clean training partition using training-only parameters
    train_imputed = train_raw.copy()
    missing_train_mask = train_imputed["waste_quantity_kg"].isna()
    train_missing_imputed = int(missing_train_mask.sum())
    if train_missing_imputed > 0:
        train_imputed.loc[missing_train_mask, "waste_quantity_kg"] = (
            train_imputed.loc[missing_train_mask, "location"]
            .map(lambda loc: train_loc_medians.get(loc, train_global_median))
        )

    valid_train_dfs = []
    outliers_removed = 0
    for loc, grp in train_imputed.groupby("location"):
        if loc in train_iqr_bounds:
            lo, hi = train_iqr_bounds[loc]
            mask = (grp["waste_quantity_kg"] >= lo) & (grp["waste_quantity_kg"] <= hi)
            outliers_removed += int((~mask).sum())
            kept = grp[mask]
            valid_train_dfs.append(kept if not kept.empty else grp)
        else:
            valid_train_dfs.append(grp)
    train_clean = pd.concat(valid_train_dfs, ignore_index=True).sort_values(["location", "date"]).reset_index(drop=True)

    train_global_mean = float(train_clean["waste_quantity_kg"].mean())
    train_loc_means = train_clean.groupby("location")["waste_quantity_kg"].mean().to_dict()

    # Step 4: Prepare test partition (keep real observed ground-truth rows only; drop NaN targets)
    test_missing_dropped = int(test_raw["waste_quantity_kg"].isna().sum())
    test_clean = test_raw.dropna(subset=["waste_quantity_kg"]).sort_values(["location", "date"]).reset_index(drop=True)
    if test_clean.empty:
        raise ValueError("Test period contains no valid observed waste_quantity_kg ground-truth records.")

    # Step 5: Fit LabelEncoder EXCLUSIVELY on training locations
    from sklearn.preprocessing import LabelEncoder
    encoder = LabelEncoder()
    encoder.fit(train_clean["location"].astype(str))
    class_to_id = {cls: idx for idx, cls in enumerate(encoder.classes_)}
    unseen_test_locations = sorted(set(test_clean["location"].astype(str)) - set(encoder.classes_))

    train_clean["location_encoded"] = train_clean["location"].astype(str).map(class_to_id).astype(int)
    test_clean["location_encoded"] = (
        test_clean["location"].astype(str).map(lambda x: class_to_id.get(x, -1)).astype(int)
    )

    # Step 6: Compute training features strictly within train_clean
    train_clean["day_of_week_num"] = train_clean["date"].dt.dayofweek
    train_clean["month_num"] = train_clean["date"].dt.month
    train_clean["is_weekend"] = (train_clean["date"].dt.dayofweek >= 5).astype(int)
    train_clean["lag_1"] = train_clean.groupby("location")["waste_quantity_kg"].shift(1)
    train_clean["lag_7"] = train_clean.groupby("location")["waste_quantity_kg"].shift(7)
    train_clean["rolling_7_mean"] = train_clean.groupby("location")["waste_quantity_kg"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )

    train_loc_fallback = train_clean["location"].map(lambda loc: train_loc_means.get(loc, train_global_mean))
    train_clean["rolling_7_mean"] = train_clean["rolling_7_mean"].fillna(train_loc_fallback)
    train_clean["lag_1"] = train_clean["lag_1"].fillna(train_clean["rolling_7_mean"]).fillna(train_loc_fallback)
    train_clean["lag_7"] = train_clean["lag_7"].fillna(train_clean["rolling_7_mean"]).fillna(train_loc_fallback)

    # Step 7: Build training history per location (strictly < cutoff_date) for recursive multi-day evaluation
    train_history_by_location: Dict[str, List[float]] = {
        loc: grp["waste_quantity_kg"].astype(float).tolist()
        for loc, grp in train_clean.groupby("location")
    }

    # Step 8: Build 1-step walk-forward test features (vectorized array loop, strictly prior dates < t)
    test_clean["day_of_week_num"] = test_clean["date"].dt.dayofweek
    test_clean["month_num"] = test_clean["date"].dt.month
    test_clean["is_weekend"] = (test_clean["date"].dt.dayofweek >= 5).astype(int)

    n_test = len(test_clean)
    wf_lag_1 = np.empty(n_test, dtype=np.float64)
    wf_lag_7 = np.empty(n_test, dtype=np.float64)
    wf_roll_7 = np.empty(n_test, dtype=np.float64)

    wf_histories = {loc: list(hist) for loc, hist in train_history_by_location.items()}
    test_locs_arr = test_clean["location"].to_numpy()
    test_vals_arr = test_clean["waste_quantity_kg"].to_numpy(dtype=np.float64)

    for i in range(n_test):
        loc = test_locs_arr[i]
        hist = wf_histories.get(loc)
        if hist:
            n_h = len(hist)
            tail = hist[-7:]
            r7 = sum(tail) / len(tail)
            wf_lag_1[i] = hist[-1]
            wf_lag_7[i] = hist[-7] if n_h >= 7 else r7
            wf_roll_7[i] = r7
        else:
            fb = float(train_loc_means.get(loc, train_global_mean))
            wf_lag_1[i] = fb
            wf_lag_7[i] = fb
            wf_roll_7[i] = fb
            hist = []
            wf_histories[loc] = hist
        # Append observed value at date t ONLY after building features for date t
        hist.append(float(test_vals_arr[i]))

    test_clean["lag_1"] = wf_lag_1
    test_clean["lag_7"] = wf_lag_7
    test_clean["rolling_7_mean"] = wf_roll_7

    X_train = train_clean[FEATURE_COLS].copy().reset_index(drop=True)
    y_train = train_clean["waste_quantity_kg"].astype(float).copy().reset_index(drop=True)
    X_test_walkforward = test_clean[FEATURE_COLS].copy().reset_index(drop=True)
    y_test = test_clean["waste_quantity_kg"].astype(float).copy().reset_index(drop=True)

    metadata: Dict[str, Any] = {
        "cutoff_date": pd.to_datetime(cutoff_date).strftime("%Y-%m-%d"),
        "train_date_range": (
            pd.to_datetime(train_clean["date"].min()).strftime("%Y-%m-%d"),
            pd.to_datetime(train_clean["date"].max()).strftime("%Y-%m-%d"),
        ),
        "test_date_range": (
            pd.to_datetime(test_clean["date"].min()).strftime("%Y-%m-%d"),
            pd.to_datetime(test_clean["date"].max()).strftime("%Y-%m-%d"),
        ),
        "train_samples": len(X_train),
        "test_samples": len(X_test_walkforward),
        "leakage_prevented": True,
        "imputation_source": "Training Period Only",
        "train_missing_imputed": train_missing_imputed,
        "train_outliers_removed": outliers_removed,
        "test_missing_targets_dropped": test_missing_dropped,
        "unseen_test_locations": unseen_test_locations,
        "encoder_classes": list(encoder.classes_),
        "train_global_mean": train_global_mean,
        "train_loc_means": train_loc_means,
        "train_history_by_location": train_history_by_location,
        "test_eval_df": test_clean[[
            "date", "location", "location_encoded",
            "day_of_week_num", "month_num", "is_weekend", "waste_quantity_kg"
        ]].copy().reset_index(drop=True),
        "normalization_stats": norm_stats,
    }

    return X_train, X_test_walkforward, y_train, y_test, FEATURE_COLS, encoder, metadata
