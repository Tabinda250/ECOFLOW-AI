"""
pages/02_Waste_Prediction.py
EcoFlow AI — Waste Prediction Module (cached ML models & fast recursive forecasting)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import datetime
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.ui_helper import init_page, render_header, get_settings, get_dataset_key
from modules.ml_models import get_trained_models
from modules.analytics import get_normalized_dataset
from config.settings import COLORS, LOCATIONS


@st.cache_data(show_spinner=False, max_entries=16)
def _get_location_averages(_norm_df: pd.DataFrame, dataset_key: str):
    _ = dataset_key
    locs = sorted(_norm_df["location"].unique().tolist())
    means = _norm_df.groupby("location")["waste_quantity_kg"].mean().dropna().to_dict()
    return locs, means


@st.cache_data(show_spinner=False, max_entries=16)
def _build_forecast_trajectory_fig(
    _loc_df: pd.DataFrame,
    cache_key: str,
    target_date_str: str,
    lr_val: float,
    rf_val: float,
):
    _ = cache_key
    fig = go.Figure()
    if _loc_df is not None and not _loc_df.empty:
        fig.add_trace(go.Scatter(
            x=_loc_df["date"],
            y=_loc_df["waste_quantity_kg"],
            mode="lines+markers",
            name="Historical Recorded Waste (< Target Date)",
            line=dict(color=COLORS["secondary"], width=2),
            marker=dict(size=4),
        ))
    target_dt = pd.to_datetime(target_date_str)
    fig.add_trace(go.Scatter(
        x=[target_dt],
        y=[lr_val],
        mode="markers",
        name="Forecast (Linear Regression)",
        marker=dict(color=COLORS["accent"], size=12, symbol="diamond"),
    ))
    fig.add_trace(go.Scatter(
        x=[target_dt],
        y=[rf_val],
        mode="markers+text",
        name="Forecast (Random Forest)",
        text=[f"RF: {rf_val:.1f} kg"],
        textposition="top center",
        marker=dict(color="#E05252", size=14, symbol="star"),
    ))
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, title="Date"),
        yaxis=dict(gridcolor="#E8EDE4", title="Waste (kg)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


init_page("Waste Prediction", "🤖")

render_header(
    "Waste Prediction Module",
    "Forecast location-specific waste accumulation using trained Scikit-learn models (Linear Regression & Random Forest)."
)

df = st.session_state.get("dataset")
if df is None or df.empty:
    st.warning("⚠️ No dataset loaded. Please navigate to **Dataset Management** to load the sample data or upload a CSV/Excel file.")
    st.stop()

settings = get_settings()
cfg_trees = int(settings["rf_n_estimators"])
cfg_depth = int(settings["rf_max_depth"])
cfg_split = float(settings["test_split_ratio"])
high_thresh = float(settings["high_priority_threshold_kg"])
med_thresh = float(settings["medium_priority_threshold_kg"])

dataset_key = get_dataset_key(df)
norm_df = get_normalized_dataset(df, dataset_key)

# Retrieve cached models shared across Waste Prediction & Model Performance (retrains ONLY if dataset or hyperparams change)
models, training_error = get_trained_models(
    df,
    dataset_key=dataset_key,
    n_estimators=cfg_trees,
    max_depth=cfg_depth,
    test_ratio=cfg_split,
)
if models is not None and getattr(models, "is_trained", False):
    if st.session_state.get("trained_models") is not models:
        st.session_state["trained_models"] = models
        st.session_state["model_metrics"] = {"lr": models.lr_metrics, "rf": models.rf_metrics}
        st.session_state["models_trained"] = True
else:
    st.session_state["trained_models"] = None
    st.session_state["model_metrics"] = {}
    st.session_state["models_trained"] = False

# ── Primary Prediction Form ───────────────────────────────────────────────────
st.markdown("### 🔮 Interactive Waste Generation Forecaster")
st.markdown("Configure location, target date, waste stream allocation, and recent baseline load, then click **Predict Waste Quantity**:")

active_locations, loc_means = _get_location_averages(norm_df, dataset_key)
if not active_locations:
    active_locations = LOCATIONS

WASTE_CATEGORY_FACTORS = {
    "Total Mixed Solid Waste (100% of Forecast)": 1.00,
    "Organic & Food Fraction (Est. 65% Share)": 0.65,
    "Recyclable Dry Fraction (Est. 25% Share)": 0.25,
    "Hazardous & E-Waste Fraction (Est. 10% Share)": 0.10,
}

with st.container(border=True):
    col_in1, col_in2 = st.columns(2)
    with col_in1:
        selected_location = st.selectbox(
            "📍 Campus Location Selection",
            options=active_locations,
            index=0,
            key="pred_input_loc",
            help="Select the institutional campus point to forecast."
        )

        # Synchronize default historical baseline whenever the user switches location
        default_base = round(float(loc_means.get(selected_location, 12.0)), 1)
        default_base = min(500.0, max(0.5, default_base))
        if st.session_state.get("_prev_pred_loc") != selected_location or "pred_input_base" not in st.session_state:
            st.session_state["pred_input_base"] = default_base
            st.session_state["_prev_pred_loc"] = selected_location

        waste_category = st.selectbox(
            "🏷️ Waste Stream Category",
            options=list(WASTE_CATEGORY_FACTORS.keys()),
            index=0,
            key="pred_input_cat",
            help="The ML models forecast total daily waste; non-mixed selections apply an indicative waste-stream share factor."
        )

    with col_in2:
        tomorrow = datetime.date.today() + datetime.timedelta(days=1)
        selected_date = st.date_input(
            "📅 Target Prediction Date",
            value=tomorrow,
            min_value=datetime.date(2020, 1, 1),
            max_value=datetime.date.today() + datetime.timedelta(days=180),
            key="pred_input_date",
            help="Target calendar date for scheduled waste collection (forecasts recursively without using future actuals)."
        )

        historical_input = st.number_input(
            "⚖️ Recent Baseline Waste Quantity (kg)",
            min_value=0.5,
            max_value=500.0,
            step=0.5,
            key="pred_input_base",
            help="Most recent observed daily waste for this facility (used as the lag-1 anchor for forecasting)."
        )

    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
    predict_clicked = st.button("🔮 Predict Waste Quantity", type="primary", width="stretch")

# ── Execute Prediction Pipeline ───────────────────────────────────────────────
if models is None or not getattr(models, "is_trained", False):
    st.error("❌ Machine learning models failed to train on the active dataset.")
    if training_error:
        with st.expander("🔍 View Model Training Error Details", expanded=True):
            st.code(training_error)
    st.info("Please inspect your dataset in **Dataset Management** (ensure valid dates, locations, and at least 15 numeric waste rows).")
else:
    lr_metrics = getattr(models, "lr_metrics", None) or {}
    rf_metrics = getattr(models, "rf_metrics", None) or {}
    lr_mae = float(lr_metrics.get("mae", 0.0))
    rf_mae = float(rf_metrics.get("mae", 0.0))
    lr_is_best = (models.best_model_key == "lr")

    current_input_sig = (dataset_key, selected_location, str(selected_date), waste_category, round(float(historical_input), 2))

    if predict_clicked:
        try:
            cat_mult = WASTE_CATEGORY_FACTORS.get(waste_category, 1.0)
            forecast_out = models.forecast_future(
                df=norm_df,
                location=selected_location,
                target_date=selected_date,
                baseline_kg=float(historical_input),
                category_multiplier=cat_mult,
            )

            lr_pred_val = float(forecast_out["lr_pred_kg"])
            rf_pred_val = float(forecast_out["rf_pred_kg"])
            rec_pred_val = float(forecast_out["recommended_pred_kg"])

            if rec_pred_val >= high_thresh:
                prio_badge = "🔴 High Priority"
                prio_bg = "#E05252"
            elif rec_pred_val >= med_thresh:
                prio_badge = "🟡 Medium Priority"
                prio_bg = "#E09332"
            else:
                prio_badge = "🟢 Normal Priority"
                prio_bg = "#16866A"

            preds_dict = st.session_state.get("predictions", {})
            preds_dict[selected_location] = rec_pred_val
            st.session_state["predictions"] = preds_dict
            st.session_state.pop("_last_route_signature", None)

            st.session_state["latest_prediction"] = {
                "input_sig": current_input_sig,
                "location": selected_location,
                "date": selected_date,
                "waste_category": waste_category,
                "category_multiplier": cat_mult,
                "historical_input": float(historical_input),
                "lr_pred_val": lr_pred_val,
                "rf_pred_val": rf_pred_val,
                "rec_pred_val": rec_pred_val,
                "recommended_model": forecast_out["recommended_model"],
                "horizon_days": forecast_out["horizon_days"],
                "is_known_location": forecast_out["is_known_location"],
                "prio_badge": prio_badge,
                "prio_bg": prio_bg,
                "lr_err_margin": lr_mae,
                "rf_err_margin": rf_mae,
                "loc_df": forecast_out["history_df"],
            }
            st.session_state["prediction_just_generated"] = True

        except Exception as exc:
            st.error(f"Prediction execution failed: {exc}")

    latest_pred = st.session_state.get("latest_prediction")

    if latest_pred is not None:
        if latest_pred.get("input_sig") != current_input_sig:
            st.info("ℹ️ Form inputs have changed since the last prediction. Click **🔮 Predict Waste Quantity** to refresh the forecast.")

        if st.session_state.pop("prediction_just_generated", False):
            st.success(
                f"✅ Prediction generated for **{latest_pred['location']}** on **{latest_pred['date'].strftime('%A, %d %B %Y')}** "
                f"(Recursive horizon: {latest_pred['horizon_days']} day(s) · Baseline: {latest_pred['historical_input']:.1f} kg). "
                f"Shared with Overview Dashboard & Smart Route Optimizer."
            )

        if not latest_pred.get("is_known_location", True):
            st.warning(
                f"⚠️ '{latest_pred['location']}' was not present in the training split. "
                "The forecast was generated using safe fallback encoding and your provided baseline."
            )

        st.markdown(f"### 📊 Forecast Results: {latest_pred['location']} on {latest_pred['date'].strftime('%A, %d %B %Y')}")

        lr_title = "Model 1: Linear Regression (Lower Test MAE 🏆)" if lr_is_best else "Model 1: Linear Regression"
        rf_title = "Model 2: Random Forest" if lr_is_best else "Model 2: Random Forest (Lower Test MAE 🏆)"
        lr_border = "#16866A" if lr_is_best else "#C5A66A"
        rf_border = "#C5A66A" if lr_is_best else "#16866A"

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            badge_lr = (
                f'<span style="background:{latest_pred["prio_bg"]}; color:#fff; border-radius:999px; padding:0.15rem 0.6rem; font-size:0.75rem; font-weight:700;">{latest_pred["prio_badge"]}</span>'
                if lr_is_best else ""
            )
            st.markdown(f"""
            <div style="background:#FFFFFF; border-radius:12px; padding:1.3rem; border-left:4px solid {lr_border}; box-shadow:0 2px 8px rgba(0,0,0,0.06);">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="color:{lr_border}; font-size:0.85rem; font-weight:700; text-transform:uppercase;">{lr_title}</span>
                    {badge_lr}
                </div>
                <div style="font-size:2.2rem; font-weight:800; color:#123D32; margin:0.3rem 0;">{latest_pred['lr_pred_val']:.2f} kg</div>
                <div style="font-size:0.85rem; color:#555;">Stream: <strong>{latest_pred['waste_category']}</strong></div>
                <div style="font-size:0.8rem; color:#888; margin-top:0.3rem;">Out-of-sample recursive MAE: ± {latest_pred['lr_err_margin']:.3f} kg</div>
            </div>
            """, unsafe_allow_html=True)

        with res_col2:
            badge_rf = (
                f'<span style="background:{latest_pred["prio_bg"]}; color:#fff; border-radius:999px; padding:0.15rem 0.6rem; font-size:0.75rem; font-weight:700;">{latest_pred["prio_badge"]}</span>'
                if not lr_is_best else ""
            )
            st.markdown(f"""
            <div style="background:#FFFFFF; border-radius:12px; padding:1.3rem; border-left:4px solid {rf_border}; box-shadow:0 2px 8px rgba(0,0,0,0.06);">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="color:{rf_border}; font-size:0.85rem; font-weight:700; text-transform:uppercase;">{rf_title}</span>
                    {badge_rf}
                </div>
                <div style="font-size:2.2rem; font-weight:800; color:#123D32; margin:0.3rem 0;">{latest_pred['rf_pred_val']:.2f} kg</div>
                <div style="font-size:0.85rem; color:#555;">Stream: <strong>{latest_pred['waste_category']}</strong></div>
                <div style="font-size:0.8rem; color:#888; margin-top:0.3rem;">Out-of-sample recursive MAE: ± {latest_pred['rf_err_margin']:.3f} kg</div>
            </div>
            """, unsafe_allow_html=True)

        st.caption(
            f"ℹ️ *Active Leader on Test Set: **{models.best_model_name}** (MAE: {min(lr_mae, rf_mae):.3f} kg). "
            f"Multi-day forecasts step forward recursively ({latest_pred['horizon_days']} day(s)) using strictly prior observations and never peek at future actuals.*"
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"### 📈 Historical Waste Trajectory for {latest_pred['location']}")
        traj_key = f"{dataset_key}|{latest_pred['location']}|{latest_pred['date']}|{latest_pred['lr_pred_val']}|{latest_pred['rf_pred_val']}"
        fig_loc_trend = _build_forecast_trajectory_fig(
            latest_pred["loc_df"],
            traj_key,
            str(latest_pred["date"]),
            latest_pred["lr_pred_val"],
            latest_pred["rf_pred_val"],
        )
        st.plotly_chart(fig_loc_trend, width="stretch", config={"displaylogo": False})

    else:
        st.info("👉 **Ready to forecast:** Configure the location, date, waste category, and baseline quantity above, then click **🔮 Predict Waste Quantity**.")

# ── Model Performance & Benchmark Strip ───────────────────────────────────────
st.markdown("---")
st.markdown("### 📊 Validation Performance Benchmark (Leakage-Free Recursive Multi-Day Test)")

if models is not None and getattr(models, "is_trained", False):
    lr_m = getattr(models, "lr_metrics", None) or {}
    rf_m = getattr(models, "rf_metrics", None) or {}

    lr_mae = float(lr_m.get("mae", 0.0))
    rf_mae = float(rf_m.get("mae", 0.0))
    lr_rmse = float(lr_m.get("rmse", 0.0))
    rf_rmse = float(rf_m.get("rmse", 0.0))
    lr_r2 = float(lr_m.get("r2", 0.0))
    rf_r2 = float(rf_m.get("r2", 0.0))

    col_b1, col_b2, col_b3, col_b4 = st.columns(4)
    with col_b1:
        st.metric("Linear Regression MAE", f"{lr_mae:.3f} kg", delta=f"R² = {lr_r2:.3f}", delta_color="off")
    with col_b2:
        st.metric("Random Forest MAE", f"{rf_mae:.3f} kg", delta=f"{rf_mae - lr_mae:+.3f} kg vs LR", delta_color="inverse")
    with col_b3:
        st.metric("Linear Regression RMSE", f"{lr_rmse:.3f} kg")
    with col_b4:
        st.metric("Random Forest RMSE", f"{rf_rmse:.3f} kg", delta=f"R² = {rf_r2:.3f}", delta_color="off")

    with st.expander("📋 View Out-of-Sample Recursive Test Predictions Sample", expanded=False):
        try:
            sample_test_df = models.get_test_sample_preview(25)
            if sample_test_df is not None:
                st.dataframe(sample_test_df, width="stretch", hide_index=True)
            else:
                st.info("Validation split details are not currently stored in memory.")
        except Exception as exc:
            st.error(f"Sample preview could not be generated: {exc}")
else:
    st.info("💡 Validation benchmarks will display once models are trained.")

# ── Retraining Hyperparameters (Synchronized with Settings) ───────────────────
with st.expander("⚙️ Model Hyperparameters & Manual Retraining", expanded=False):
    st.markdown("Adjust hyperparameters and retrain both models (changes also sync with **Settings**):")
    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        new_trees = st.slider("Random Forest Trees", 50, 400, cfg_trees, 25, key="new_trees_slider")
    with col_t2:
        new_depth = st.slider("Random Forest Max Depth", 3, 25, cfg_depth, 1, key="new_depth_slider")
    with col_t3:
        new_split = st.slider("Validation Split Ratio", 0.10, 0.40, cfg_split, 0.05, key="new_split_slider")

    if st.button("🔄 Retrain Models with Selected Parameters"):
        with st.spinner("Retraining Linear Regression and Random Forest with leakage-free temporal validation..."):
            settings["rf_n_estimators"] = int(new_trees)
            settings["rf_max_depth"] = int(new_depth)
            settings["test_split_ratio"] = float(new_split)
            st.session_state["app_settings"] = settings
            retrained_models, retrain_err = get_trained_models(
                df,
                dataset_key=dataset_key,
                n_estimators=new_trees,
                max_depth=new_depth,
                test_ratio=new_split,
                force_retrain=True,
            )
            if retrained_models is not None:
                st.session_state["trained_models"] = retrained_models
                st.session_state["model_metrics"] = {"lr": retrained_models.lr_metrics, "rf": retrained_models.rf_metrics}
                st.session_state["models_trained"] = True
                st.session_state.pop("latest_prediction", None)
                st.success("✅ Models retrained successfully with updated hyperparameters!")
                st.rerun()
            else:
                st.error(f"Retraining failed: {retrain_err}")
