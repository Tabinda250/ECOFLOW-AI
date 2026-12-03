"""
modules/ui_helper.py — Cached shared UI layout, styling, settings, and session state management for EcoFlow AI.
"""

import os
import sys
import math
import streamlit as st
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.settings import LOCATIONS, LOCATION_COORDS, APP_NAME, APP_VERSION, APP_SUBTITLE, COLORS
from modules.data_loader import load_sample_data, compute_dataset_fingerprint


DEFAULT_APP_SETTINGS = {
    "fuel_cost_per_km": 14.50,
    "high_priority_threshold_kg": 12.0,
    "medium_priority_threshold_kg": 7.0,
    "rf_n_estimators": 100,
    "rf_max_depth": 10,
    "test_split_ratio": 0.20,
    "ortools_first_solution": "PATH_CHEAPEST_ARC",
    "ortools_metaheuristic": "GUIDED_LOCAL_SEARCH",
    "ortools_time_limit_sec": 3,
}


@st.cache_resource(show_spinner=False)
def _load_css_cached(css_path: str) -> str:
    """Read and cache assets/styles.css once per server process (zero disk stat/read per rerun)."""
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            return f"<style>{f.read()}</style>"
    return ""


def get_settings() -> dict:
    """Return active shared application settings dict from session state."""
    if "app_settings" not in st.session_state or not isinstance(st.session_state["app_settings"], dict):
        st.session_state["app_settings"] = DEFAULT_APP_SETTINGS.copy()
    else:
        for k, v in DEFAULT_APP_SETTINGS.items():
            if k not in st.session_state["app_settings"]:
                st.session_state["app_settings"][k] = v
    return st.session_state["app_settings"]


def get_dataset_key(df: pd.DataFrame = None) -> str:
    """
    Return the active dataset fingerprint key in O(1) from session state when available,
    computing and caching it on first access.
    """
    if df is None:
        df = st.session_state.get("dataset")
    if df is None or (isinstance(df, pd.DataFrame) and df.empty):
        return "empty"
    existing_key = st.session_state.get("dataset_key")
    if existing_key and st.session_state.get("_dataset_obj_id") == id(df):
        return existing_key
    new_key = compute_dataset_fingerprint(df)
    st.session_state["dataset_key"] = new_key
    st.session_state["_dataset_obj_id"] = id(df)
    return new_key


def set_active_dataset(df: pd.DataFrame, is_custom: bool = False):
    """Atomically set the active dataset, update its fingerprint key, sync locations, and clear derived caches."""
    st.session_state["dataset"] = df
    st.session_state["is_custom_dataset"] = bool(is_custom)
    if df is not None and not df.empty:
        st.session_state["dataset_key"] = compute_dataset_fingerprint(df)
        st.session_state["_dataset_obj_id"] = id(df)
        sync_locations_from_dataset(df)
    else:
        st.session_state["dataset_key"] = "empty"
        st.session_state["_dataset_obj_id"] = None
    invalidate_derived_state(clear_models=True, clear_routes=True, clear_reports=True)


def invalidate_derived_state(clear_models: bool = True, clear_routes: bool = True, clear_reports: bool = True):
    """Invalidate cached models, predictions, routes, and compiled reports when upstream data/settings change."""
    if clear_models:
        st.session_state["models_trained"] = False
        st.session_state["trained_models"] = None
        st.session_state["model_metrics"] = {}
        st.session_state["predictions"] = {}
        st.session_state.pop("latest_prediction", None)
        st.session_state.pop("prediction_just_generated", None)
    if clear_routes:
        st.session_state["route_results"] = {}
        st.session_state.pop("_last_route_signature", None)
    if clear_reports:
        st.session_state.pop("_last_pdf_bytes", None)
        st.session_state.pop("_last_pdf_sig", None)
        st.session_state.pop("_last_csv_bytes", None)
        st.session_state.pop("_last_csv_sig", None)
        st.session_state.pop("_cleaned_df", None)
        st.session_state.pop("_cleaned_base_df", None)


def sync_locations_from_dataset(df: pd.DataFrame):
    """
    Synchronize active locations and coordinates when a new dataset is loaded.
    Assigns deterministic demo campus offsets for any newly discovered locations lacking coordinates.
    """
    if df is None or df.empty or "location" not in df.columns:
        return
    ds_locs = sorted(df["location"].dropna().astype(str).str.strip().unique().tolist())
    ds_locs = [loc for loc in ds_locs if loc and loc.lower() != "nan"]
    if not ds_locs:
        return

    coords = st.session_state.get("location_coords", LOCATION_COORDS.copy()).copy()
    base_lat, base_lon = 12.9716, 77.5946
    for idx, loc in enumerate(ds_locs):
        if loc not in coords:
            angle = (idx * 137.5) * math.pi / 180.0
            radius = 0.0008 + (idx % 4) * 0.0004
            coords[loc] = (
                round(base_lat + radius * math.cos(angle), 5),
                round(base_lon + radius * math.sin(angle), 5),
            )
    st.session_state["locations"] = ds_locs
    st.session_state["location_coords"] = coords


def init_page(page_title: str, page_icon: str = "🌿"):
    """
    Fast, cached page initialization for every page:
    1. Sets Streamlit page config
    2. Injects cached CSS styling (zero repeated disk I/O)
    3. Initializes session state variables once
    4. Auto-loads cached sample data on first visit only
    5. Renders shared sidebar branding and status
    """
    try:
        st.set_page_config(
            page_title=f"{page_title} · EcoFlow AI",
            page_icon=page_icon,
            layout="wide",
            initial_sidebar_state="expanded",
        )
    except Exception:
        pass

    # Inject cached custom CSS (zero repeated disk stat/read syscalls)
    css_path = os.path.join(ROOT, "assets", "styles.css")
    css_html = _load_css_cached(css_path)
    if css_html:
        st.markdown(css_html, unsafe_allow_html=True)

    # Initialize session state once (only auto-load sample dataset on first visit)
    if "dataset" not in st.session_state:
        try:
            sample_df = load_sample_data()
            st.session_state["dataset"] = sample_df
            st.session_state["is_custom_dataset"] = False
            st.session_state["dataset_key"] = compute_dataset_fingerprint(sample_df)
            st.session_state["_dataset_obj_id"] = id(sample_df)
        except Exception:
            st.session_state["dataset"] = None
            st.session_state["dataset_key"] = "empty"

    get_settings()

    if "models_trained" not in st.session_state:
        st.session_state["models_trained"] = False
    if "trained_models" not in st.session_state:
        st.session_state["trained_models"] = None
    if "model_metrics" not in st.session_state:
        st.session_state["model_metrics"] = {}
    if "predictions" not in st.session_state:
        st.session_state["predictions"] = {}
    if "route_results" not in st.session_state:
        st.session_state["route_results"] = {}
    if "locations" not in st.session_state:
        st.session_state["locations"] = LOCATIONS.copy()
    if "location_coords" not in st.session_state:
        st.session_state["location_coords"] = LOCATION_COORDS.copy()

    # Shared sidebar
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-logo">
                <span class="logo-icon">🌿</span>
                <div class="logo-title">{APP_NAME}</div>
                <div class="logo-subtitle">{APP_SUBTITLE}</div>
                <span class="version-badge">v{APP_VERSION}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        df = st.session_state.get("dataset")
        if df is not None and not df.empty:
            n_recs = len(df)
            n_locs = int(df["location"].nunique()) if "location" in df.columns else 0
            is_custom = st.session_state.get("is_custom_dataset", False)
            source_label = "Custom Upload Active" if is_custom else "Synthetic Demo Data Active"
            st.markdown(
                f"""
                <div style="
                    background: rgba(22,134,106,0.12);
                    border-radius: 8px;
                    padding: 0.6rem 0.8rem;
                    border-left: 3px solid #16866A;
                    font-size: 0.8rem;
                    color: #123D32;
                    margin-bottom: 0.6rem;
                ">
                ✅ <strong>{source_label}</strong><br>
                {n_recs:,} records · {n_locs} locations
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="
                    background: rgba(224,82,82,0.1);
                    border-radius: 8px;
                    padding: 0.6rem 0.8rem;
                    border-left: 3px solid #E05252;
                    font-size: 0.8rem;
                    color: #8a2020;
                    margin-bottom: 0.6rem;
                ">
                ⚠️ <strong>No Dataset Loaded</strong><br>
                Visit Dataset Management to load.
                </div>
                """,
                unsafe_allow_html=True,
            )

        if st.session_state.get("models_trained", False):
            st.markdown(
                """
                <div style="
                    background: rgba(22,134,106,0.12);
                    border-radius: 8px;
                    padding: 0.5rem 0.8rem;
                    border-left: 3px solid #16866A;
                    font-size: 0.8rem;
                    color: #123D32;
                    margin-bottom: 0.6rem;
                ">
                🤖 <strong>AI Models Trained</strong><br>
                Linear Regression & Random Forest
                </div>
                """,
                unsafe_allow_html=True,
            )

        route_res = st.session_state.get("route_results", {})
        if route_res and "optimized_distance_km" in route_res:
            saved = float(route_res.get("distance_saved_km", 0.0))
            st.markdown(
                f"""
                <div style="
                    background: rgba(197,166,106,0.18);
                    border-radius: 8px;
                    padding: 0.5rem 0.8rem;
                    border-left: 3px solid #C5A66A;
                    font-size: 0.8rem;
                    color: #14251F;
                    margin-bottom: 0.6rem;
                ">
                🚛 <strong>Route Optimized</strong><br>
                Saved {saved:.3f} km total distance
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div style="text-align:center;font-size:0.68rem;color:#888;margin-top:1.5rem;">
                EcoFlow AI · Smart Waste Optimizer<br>© 2024
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_header(title: str, subtitle: str = ""):
    """Render a consistent premium header across pages."""
    sub_html = f'<p style="color: #16866A; font-size: 1rem; margin-top: -0.5rem; margin-bottom: 1.5rem;">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div style="margin-bottom: 1.2rem;">
            <h1 style="color: #123D32; font-weight: 800; font-size: 2.2rem; margin-bottom: 0.2rem;">{title}</h1>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
