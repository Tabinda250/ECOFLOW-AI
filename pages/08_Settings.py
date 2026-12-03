"""
pages/08_Settings.py
EcoFlow AI — Settings & System Configuration Module (lazy segmented sections)
"""

import streamlit as st
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.ui_helper import (
    init_page,
    render_header,
    get_settings,
    DEFAULT_APP_SETTINGS,
    invalidate_derived_state,
)
from modules.route_optimizer import (
    ORTOOLS_AVAILABLE,
    ORTOOLS_VERSION,
    FIRST_SOLUTION_MAP,
    METAHEURISTIC_MAP,
)
from config.settings import APP_NAME, APP_VERSION, APP_SUBTITLE, LOCATIONS, LOCATION_COORDS

init_page("Settings", "🛠️")

render_header(
    "Settings & Configuration",
    "Configure active machine learning hyperparameters, OR-Tools solver options, operational thresholds, and platform metadata."
)

settings = get_settings()

SET_SECTIONS = [
    "⚙️ Operational Thresholds",
    "🤖 ML & OR-Tools Configuration",
    "🎨 Visual Theme & Palette",
    "📖 About & Specifications",
]
active_set_section = st.segmented_control(
    "Settings Section",
    options=SET_SECTIONS,
    default=SET_SECTIONS[0],
    selection_mode="single",
    required=True,
    key="settings_section_nav",
    label_visibility="collapsed",
    width="stretch",
) or SET_SECTIONS[0]

st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

# ── Section 1: Operational Thresholds ─────────────────────────────────────────
if active_set_section == SET_SECTIONS[0]:
    st.markdown("### Active Operational Parameters")
    st.markdown(
        "These parameters directly control priority badge classifications across the **Overview Dashboard**, "
        "**Waste Prediction**, **Location Management**, and **Smart Route Optimizer** pages, as well as estimated fuel cost savings."
    )

    with st.form("operational_settings_form"):
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown("**Priority Classification Thresholds**")
            high_thresh = st.number_input(
                "High-Priority Threshold (kg/day)",
                min_value=2.0,
                max_value=200.0,
                value=float(settings["high_priority_threshold_kg"]),
                step=0.5,
                help="Locations at or above this daily waste level are marked High Priority (Red)."
            )
            med_thresh = st.number_input(
                "Medium-Priority Threshold (kg/day)",
                min_value=0.5,
                max_value=150.0,
                value=float(settings["medium_priority_threshold_kg"]),
                step=0.5,
                help="Locations between medium and high thresholds are marked Medium Priority (Orange)."
            )

        with col_p2:
            st.markdown("**Route Fuel Cost Estimator**")
            fuel_cost = st.number_input(
                "Estimated Fuel Cost per km (INR/km)",
                min_value=1.0,
                max_value=200.0,
                value=float(settings["fuel_cost_per_km"]),
                step=0.5,
                help="Used in Smart Route Optimizer to estimate indicative fuel savings from straight-line distance reduction."
            )
            st.info(
                "ℹ️ **Informational Only (Future Enhancement):** Vehicle payload capacity (e.g. 500 kg CVRP) "
                "is **not enforced** by the current single-vehicle TSP solver and is intentionally excluded from active controls."
            )

        save_ops = st.form_submit_button("💾 Save Operational Thresholds", type="primary")
        if save_ops:
            if med_thresh >= high_thresh:
                st.error("Medium-Priority threshold must be strictly lower than High-Priority threshold.")
            else:
                settings["high_priority_threshold_kg"] = float(high_thresh)
                settings["medium_priority_threshold_kg"] = float(med_thresh)
                settings["fuel_cost_per_km"] = float(fuel_cost)
                st.session_state["app_settings"] = settings
                st.success("✅ Operational thresholds saved and applied across all pages!")

    st.markdown("---")
    st.markdown("### ⚠️ Danger Zone: Application State Reset")
    st.warning("Resetting restores default settings, reloads the bundled synthetic demo dataset, and clears cached models and routes.")

    if st.button("🔄 Reset Application State & Defaults", type="secondary"):
        keys_to_clear = [
            "dataset", "dataset_key", "_dataset_obj_id", "is_custom_dataset",
            "models_trained", "trained_models", "model_metrics",
            "predictions", "latest_prediction", "prediction_just_generated",
            "route_results", "_last_route_signature", "_cleaned_df", "_cleaned_base_df",
            "_last_pdf_bytes", "_last_pdf_sig", "_last_csv_bytes", "_last_csv_sig",
            "_last_uploaded_file", "_prev_pred_loc"
        ]
        for k in keys_to_clear:
            st.session_state.pop(k, None)
        st.session_state["app_settings"] = DEFAULT_APP_SETTINGS.copy()
        st.session_state["locations"] = LOCATIONS.copy()
        st.session_state["location_coords"] = LOCATION_COORDS.copy()
        st.success("✅ Application state reset to defaults. Reloading...")
        st.rerun()

# ── Section 2: ML & OR-Tools Configuration ────────────────────────────────────
elif active_set_section == SET_SECTIONS[1]:
    st.markdown("### Active Machine Learning & Routing Solver Settings")
    st.markdown(
        "Saving changes here **actively updates** model training in **Waste Prediction** / **Model Performance** "
        "and solver search parameters in **Smart Route Optimizer**."
    )

    fs_options = list(FIRST_SOLUTION_MAP.keys())
    ls_options = list(METAHEURISTIC_MAP.keys())
    cur_fs_idx = fs_options.index(settings["ortools_first_solution"]) if settings["ortools_first_solution"] in fs_options else 0
    cur_ls_idx = ls_options.index(settings["ortools_metaheuristic"]) if settings["ortools_metaheuristic"] in ls_options else 0

    with st.form("algo_settings_form"):
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown("**Scikit-learn Model Training**")
            rf_trees = st.slider(
                "Random Forest Trees (n_estimators)",
                50, 400, int(settings["rf_n_estimators"]), 25,
                help="Number of decision trees in RandomForestRegressor."
            )
            rf_depth = st.slider(
                "Random Forest Maximum Depth",
                3, 25, int(settings["rf_max_depth"]), 1,
                help="Maximum tree depth in RandomForestRegressor."
            )
            test_split = st.slider(
                "Temporal Validation Test Ratio",
                0.10, 0.40, float(settings["test_split_ratio"]), 0.05,
                help="Fraction of the most recent chronological days reserved for out-of-sample testing."
            )

        with col_m2:
            st.markdown("**Google OR-Tools TSP Solver Options**")
            solver_strategy = st.selectbox(
                "First Solution Strategy",
                options=fs_options,
                index=cur_fs_idx,
                help="Initial constructive heuristic passed to OR-Tools pywrapcp."
            )
            local_search_meta = st.selectbox(
                "Local Search Metaheuristic",
                options=ls_options,
                index=cur_ls_idx,
                help="Metaheuristic local search strategy passed to OR-Tools pywrapcp."
            )
            time_limit_sec = st.slider(
                "Solver Time Limit (seconds)",
                1, 15, int(settings["ortools_time_limit_sec"]), 1,
                help="Maximum wall-clock time OR-Tools spends improving the TSP tour."
            )
            st.caption(
                f"Detected OR-Tools Status: **{'Installed (v' + ORTOOLS_VERSION + ')' if ORTOOLS_AVAILABLE else 'Not Installed'}**"
            )

        save_algo = st.form_submit_button("💾 Save & Apply Algorithm Settings", type="primary")
        if save_algo:
            ml_changed = (
                int(rf_trees) != int(settings["rf_n_estimators"])
                or int(rf_depth) != int(settings["rf_max_depth"])
                or abs(float(test_split) - float(settings["test_split_ratio"])) > 1e-6
            )
            route_changed = (
                solver_strategy != settings["ortools_first_solution"]
                or local_search_meta != settings["ortools_metaheuristic"]
                or int(time_limit_sec) != int(settings["ortools_time_limit_sec"])
            )
            settings["rf_n_estimators"] = int(rf_trees)
            settings["rf_max_depth"] = int(rf_depth)
            settings["test_split_ratio"] = float(test_split)
            settings["ortools_first_solution"] = solver_strategy
            settings["ortools_metaheuristic"] = local_search_meta
            settings["ortools_time_limit_sec"] = int(time_limit_sec)
            st.session_state["app_settings"] = settings

            invalidate_derived_state(clear_models=ml_changed, clear_routes=route_changed, clear_reports=True)
            st.success(
                "✅ Algorithm settings saved! "
                + ("Cached ML models invalidated and will retrain automatically with your new settings. " if ml_changed else "")
                + ("Route solver will recalculate with your new OR-Tools parameters." if route_changed else "")
            )

# ── Section 3: Visual Theme & Palette (Informational) ─────────────────────────
elif active_set_section == SET_SECTIONS[2]:
    st.markdown("### EcoFlow AI Design System (Informational Reference)")
    st.caption("Theme colors are defined in `.streamlit/config.toml` and `assets/styles.css` to maintain consistent EcoFlow AI branding.")

    c_col1, c_col2, c_col3, c_col4 = st.columns(4)
    with c_col1:
        st.markdown("""
        <div style="background:#123D32; color:#fff; border-radius:10px; padding:1.2rem; text-align:center;">
            <strong>Primary Green</strong><br><code>#123D32</code><br><small>Deep Forest</small>
        </div>
        """, unsafe_allow_html=True)
    with c_col2:
        st.markdown("""
        <div style="background:#16866A; color:#fff; border-radius:10px; padding:1.2rem; text-align:center;">
            <strong>Secondary Green</strong><br><code>#16866A</code><br><small>Emerald Technology</small>
        </div>
        """, unsafe_allow_html=True)
    with c_col3:
        st.markdown("""
        <div style="background:#F7F8F3; color:#123D32; border:1px solid #16866A; border-radius:10px; padding:1.2rem; text-align:center;">
            <strong>Background</strong><br><code>#F7F8F3</code><br><small>Ivory Canvas</small>
        </div>
        """, unsafe_allow_html=True)
    with c_col4:
        st.markdown("""
        <div style="background:#C5A66A; color:#fff; border-radius:10px; padding:1.2rem; text-align:center;">
            <strong>Accent Gold</strong><br><code>#C5A66A</code><br><small>Champagne Accent</small>
        </div>
        """, unsafe_allow_html=True)

# ── Section 4: About & Specifications (Informational) ─────────────────────────
elif active_set_section == SET_SECTIONS[3]:
    st.markdown("### Project & Architecture Metadata (Informational)")

    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #123D32 0%, #16866A 100%); border-radius:16px; padding:2rem; color:#FFFFFF; box-shadow:0 8px 32px rgba(18,61,50,0.18);">
        <div style="font-size:2.8rem; margin-bottom:0.3rem;">🌿</div>
        <h2 style="margin:0 0 0.3rem; color:#FFFFFF;">{APP_NAME}</h2>
        <p style="opacity:0.9; margin:0 0 1rem; font-size:1.05rem;">{APP_SUBTITLE}</p>
        <div style="font-size:0.85rem; opacity:0.85; line-height:1.6; max-width:680px;">
            An end-to-end AI &amp; ML college engineering project combining leakage-free Scikit-learn waste forecasting
            (Linear Regression &amp; Random Forest) with Google OR-Tools TSP collection routing.
        </div>
        <div style="display:flex; gap:0.5rem; flex-wrap:wrap; margin-top:1.2rem;">
            <span style="background:rgba(255,255,255,0.2); border-radius:999px; padding:0.25rem 0.8rem; font-size:0.75rem; font-weight:700;">Python 3.12</span>
            <span style="background:rgba(255,255,255,0.2); border-radius:999px; padding:0.25rem 0.8rem; font-size:0.75rem; font-weight:700;">Streamlit</span>
            <span style="background:rgba(255,255,255,0.2); border-radius:999px; padding:0.25rem 0.8rem; font-size:0.75rem; font-weight:700;">Scikit-learn</span>
            <span style="background:rgba(255,255,255,0.2); border-radius:999px; padding:0.25rem 0.8rem; font-size:0.75rem; font-weight:700;">Google OR-Tools v{ORTOOLS_VERSION}</span>
            <span style="background:rgba(255,255,255,0.2); border-radius:999px; padding:0.25rem 0.8rem; font-size:0.75rem; font-weight:700;">Plotly</span>
            <span style="background:rgba(255,255,255,0.2); border-radius:999px; padding:0.25rem 0.8rem; font-size:0.75rem; font-weight:700;">ReportLab PDF</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="background:rgba(197,166,106,0.12); border-left:3px solid #C5A66A; padding:0.85rem 1rem; border-radius:6px; font-size:0.85rem; color:#14251F;">
        ℹ️ <strong>Scope &amp; Limitations Notice:</strong>
        (1) The bundled dataset (<code>data/sample_dataset.csv</code>) is synthetic demonstration data.
        (2) Default campus coordinates are simulated demonstration coordinates until real GPS coordinates are supplied.
        (3) Route distances use straight-line Haversine great-circle calculations rather than road-network routing.
        (4) Vehicle payload capacity constraints (CVRP) are not enforced in the current TSP implementation and remain a future enhancement.
    </div>
    """, unsafe_allow_html=True)
