"""
modules/data_loader.py
EcoFlow AI — cached CSV/Excel data loading, validation, and quality diagnostics
"""

import os
import hashlib
import pandas as pd
import streamlit as st
from typing import Tuple, List, Dict, Any

REQUIRED_COLS = ["date", "location", "waste_quantity_kg"]


@st.cache_data(show_spinner=False)
def _read_sample_csv_cached(csv_path: str) -> pd.DataFrame:
    """Read and cache the bundled synthetic demonstration CSV (returns mutation-safe DataFrame)."""
    return pd.read_csv(csv_path)


def load_sample_data() -> pd.DataFrame:
    """Load the bundled synthetic demonstration dataset (zero-copy cached in memory)."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "sample_dataset.csv")
    return _read_sample_csv_cached(csv_path)


def compute_dataset_fingerprint(df: pd.DataFrame) -> str:
    """
    Compute a fast, deterministic content fingerprint for any active DataFrame.
    Used as cache key for ML models, analytics, and charts so dataset changes
    immediately invalidate all downstream cached results.
    """
    if df is None or df.empty:
        return "empty"
    h = hashlib.md5()
    h.update(f"{df.shape}|{tuple(df.columns)}".encode("utf-8"))
    # Hash sampled + boundary rows and aggregate stats for O(1)/fast strong sensitivity
    n = len(df)
    sample_idx = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
    sub = df.iloc[sample_idx]
    h.update(pd.util.hash_pandas_object(sub, index=True).to_numpy().tobytes())
    if "waste_quantity_kg" in df.columns:
        s = pd.to_numeric(df["waste_quantity_kg"], errors="coerce")
        h.update(f"{s.sum(skipna=True):.6f}|{int(s.isna().sum())}|{s.min(skipna=True)}|{s.max(skipna=True)}".encode("utf-8"))
    if "location" in df.columns:
        h.update(f"{int(df['location'].nunique(dropna=True))}".encode("utf-8"))
    return h.hexdigest()


def load_uploaded_data(file) -> pd.DataFrame:
    """Load a user-uploaded CSV or Excel (.xlsx/.xls) file into a DataFrame."""
    if hasattr(file, "seek"):
        try:
            file.seek(0)
        except Exception:
            pass
    filename = str(getattr(file, "name", "")).lower()
    if filename.endswith(".xlsx") or filename.endswith(".xls"):
        df = pd.read_excel(file)
    else:
        df = pd.read_csv(file)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def validate_dataset(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate that the DataFrame has the required columns and usable data quality.
    Returns (is_valid, list_of_blocking_issues).
    """
    issues: List[str] = []

    if df is None or df.empty:
        issues.append("Dataset is empty.")
        return False, issues

    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}. Required headers are: {REQUIRED_COLS}.")
        return False, issues

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    valid_date_count = int(parsed_dates.notna().sum())
    if valid_date_count == 0:
        issues.append("Column 'date' contains no parseable calendar dates.")
    elif valid_date_count < len(df) * 0.5:
        issues.append(f"Column 'date' has too many invalid/unparseable dates ({len(df) - valid_date_count}/{len(df)}).")

    loc_series = df["location"].astype(str).str.strip()
    valid_locs = ~loc_series.isin(["", "nan", "None", "NaN"])
    if int(valid_locs.sum()) == 0:
        issues.append("Column 'location' has no valid location names.")

    numeric_waste = pd.to_numeric(df["waste_quantity_kg"], errors="coerce")
    valid_numeric = int(numeric_waste.notna().sum())
    if valid_numeric == 0:
        issues.append("Column 'waste_quantity_kg' contains no valid numeric values.")
    elif valid_numeric < len(df) * 0.5:
        issues.append(f"Column 'waste_quantity_kg' has too many non-numeric or missing values ({len(df) - valid_numeric}/{len(df)}).")

    return len(issues) == 0, issues


@st.cache_data(show_spinner=False, max_entries=16)
def _compute_dataset_info_cached(_df: pd.DataFrame, dataset_key: str) -> Dict[str, Any]:
    """Cached dataset summary and quality diagnostics."""
    _ = dataset_key
    df = _df
    info: Dict[str, Any] = {
        "n_rows": len(df),
        "n_columns": len(df.columns),
    }

    if "location" in df.columns:
        locs_clean = df["location"].dropna().astype(str).str.strip()
        locs_clean = locs_clean[~locs_clean.isin(["", "nan", "None", "NaN"])]
        info["n_locations"] = int(locs_clean.nunique())
        info["locations_list"] = sorted(locs_clean.unique().tolist())
    else:
        info["n_locations"] = 0
        info["locations_list"] = []

    if "date" in df.columns:
        dates = df["date"] if pd.api.types.is_datetime64_any_dtype(df["date"]) else pd.to_datetime(df["date"], errors="coerce")
        info["invalid_dates"] = int(dates.isna().sum())
        valid_dates = dates.dropna()
        if not valid_dates.empty:
            dmin, dmax = valid_dates.min(), valid_dates.max()
            info["date_range"] = {
                "start": dmin.strftime("%Y-%m-%d"),
                "end": dmax.strftime("%Y-%m-%d"),
                "n_days": int((dmax - dmin).days) + 1,
            }
        else:
            info["date_range"] = {"start": "N/A", "end": "N/A", "n_days": 0}
    else:
        info["invalid_dates"] = 0
        info["date_range"] = {"start": "N/A", "end": "N/A", "n_days": 0}

    info["exact_duplicates"] = int(df.duplicated().sum())
    if "date" in df.columns and "location" in df.columns:
        d_col = df["date"] if pd.api.types.is_datetime64_any_dtype(df["date"]) else pd.to_datetime(df["date"], errors="coerce")
        l_col = df["location"].astype(str).str.strip()
        info["date_location_duplicates"] = int(pd.DataFrame({"d": d_col, "l": l_col}).duplicated().sum())
    else:
        info["date_location_duplicates"] = 0

    null_counts = df.isnull().sum()
    info["missing_counts"] = null_counts.to_dict()
    info["total_missing"] = int(null_counts.sum())

    if "waste_quantity_kg" in df.columns:
        series = pd.to_numeric(df["waste_quantity_kg"], errors="coerce")
        info["negative_waste_count"] = int((series < 0).sum())
        info["non_numeric_waste_count"] = int(series.isna().sum() - df["waste_quantity_kg"].isna().sum())
        valid_series = series.dropna()
        if not valid_series.empty:
            info["total_waste_kg"] = round(float(valid_series.sum()), 2)
            info["avg_waste_kg"] = round(float(valid_series.mean()), 2)
            info["max_waste_kg"] = round(float(valid_series.max()), 2)
            info["min_waste_kg"] = round(float(valid_series.min()), 2)
        else:
            info["total_waste_kg"] = 0.0
            info["avg_waste_kg"] = 0.0
            info["max_waste_kg"] = 0.0
            info["min_waste_kg"] = 0.0
    else:
        info["negative_waste_count"] = 0
        info["non_numeric_waste_count"] = 0

    return info


def get_dataset_info(df: pd.DataFrame, dataset_key: str = "") -> Dict[str, Any]:
    """Return comprehensive summary and quality diagnostics (cached by dataset fingerprint)."""
    key = dataset_key or compute_dataset_fingerprint(df)
    return _compute_dataset_info_cached(df, key)


def preprocess_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Light preprocessing for display purposes: parse dates, add day_name, sort by date."""
    work = df.copy()
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work["day_name"] = work["date"].dt.day_name()
        work = work.sort_values("date").reset_index(drop=True)
        work["date"] = work["date"].dt.strftime("%Y-%m-%d")
    return work
