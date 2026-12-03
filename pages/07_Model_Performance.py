"""
pages/07_Model_Performance.py
EcoFlow AI — Model Performance Module (shared cached models & cached diagnostic charts)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.ui_helper import init_page, render_header, get_settings, get_dataset_key
from modules.ml_models import get_trained_models
from config.settings import COLORS


@st.cache_data(show_spinner=False, max_entries=16)
def _build_perf_charts_cached(
    cache_key: str,
    _y_test: np.ndarray,
    _lr_preds: np.ndarray,
    _rf_preds: np.ndarray,
    feature_names: tuple,
    feature_importances: tuple,
):
    _ = cache_key
    min_val = float(min(_y_test.min(), _lr_preds.min(), _rf_preds.min()))
    max_val = float(max(_y_test.max(), _lr_preds.max(), _rf_preds.max()))

    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=[min_val, max_val], y=[min_val, max_val],
        mode="lines", name="Perfect Prediction (y = x)",
        line=dict(color="#888888", width=1.5, dash="dash"),
    ))
    fig_scatter.add_trace(go.Scatter(
        x=_y_test, y=_lr_preds,
        mode="markers", name="Linear Regression",
        marker=dict(color=COLORS["accent"], size=6, opacity=0.65),
    ))
    fig_scatter.add_trace(go.Scatter(
        x=_y_test, y=_rf_preds,
        mode="markers", name="Random Forest Regressor",
        marker=dict(color=COLORS["secondary"], size=6, opacity=0.65),
    ))
    fig_scatter.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Observed Ground-Truth Waste (kg)", gridcolor="#E8EDE4"),
        yaxis=dict(title="Recursive Model Forecast (kg)", gridcolor="#E8EDE4"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    lr_res = _y_test - _lr_preds
    rf_res = _y_test - _rf_preds

    fig_r1 = go.Figure()
    fig_r1.add_trace(go.Histogram(x=lr_res, nbinsx=30, marker_color=COLORS["accent"], opacity=0.75, name="LR Residuals"))
    fig_r1.update_layout(
        title="Linear Regression Residuals",
        height=260,
        margin=dict(l=10, r=10, t=35, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Error (kg)", gridcolor="#E8EDE4"),
        yaxis=dict(title="Count"),
    )

    fig_r2 = go.Figure()
    fig_r2.add_trace(go.Histogram(x=rf_res, nbinsx=30, marker_color=COLORS["secondary"], opacity=0.75, name="RF Residuals"))
    fig_r2.update_layout(
        title="Random Forest Residuals",
        height=260,
        margin=dict(l=10, r=10, t=35, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Error (kg)", gridcolor="#E8EDE4"),
        yaxis=dict(title="Count"),
    )

    fig_imp = None
    if feature_names and feature_importances:
        feat_df = pd.DataFrame({
            "Feature": list(feature_names),
            "Importance Score": list(feature_importances),
        }).sort_values("Importance Score", ascending=True)
        fig_imp = px.bar(
            feat_df,
            x="Importance Score",
            y="Feature",
            orientation="h",
            color="Importance Score",
            color_continuous_scale=[[0, "#E8EDE4"], [1, COLORS["secondary"]]],
            text_auto=".3f",
        )
        fig_imp.update_layout(
            height=300,
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(gridcolor="#E8EDE4"),
        )

    return fig_scatter, fig_r1, fig_r2, fig_imp


init_page("Model Performance", "⚙️")

render_header(
    "Model Performance Evaluation",
    "Empirical benchmarking of Linear Regression vs. Random Forest using leakage-free recursive multi-day and 1-step walk-forward temporal validation."
)

df = st.session_state.get("dataset")
if df is None or df.empty:
    st.warning("⚠️ No active dataset loaded. Please navigate to **Dataset Management** to load or upload data.")
    st.stop()

settings = get_settings()
cfg_trees = int(settings["rf_n_estimators"])
cfg_depth = int(settings["rf_max_depth"])
cfg_split = float(settings["test_split_ratio"])
dataset_key = get_dataset_key(df)

# Reuse exact cached models shared with Waste Prediction (retrains ONLY when dataset or hyperparams change)
tm, train_err = get_trained_models(
    df,
    dataset_key=dataset_key,
    n_estimators=cfg_trees,
    max_depth=cfg_depth,
    test_ratio=cfg_split,
)
if tm is not None and getattr(tm, "is_trained", False):
    if st.session_state.get("trained_models") is not tm:
        st.session_state["trained_models"] = tm
        st.session_state["model_metrics"] = {"lr": tm.lr_metrics, "rf": tm.rf_metrics}
        st.session_state["models_trained"] = True
else:
    st.error("❌ Machine learning models could not be trained on the active dataset.")
    if train_err:
        with st.expander("🔍 Error Diagnostics", expanded=True):
            st.code(train_err)
    st.stop()

lr_m = getattr(tm, "lr_metrics", None) or {}
rf_m = getattr(tm, "rf_metrics", None) or {}
lr_wf = getattr(tm, "lr_walkforward_metrics", None) or {}
rf_wf = getattr(tm, "rf_walkforward_metrics", None) or {}

lr_mae = float(lr_m.get("mae", float("inf")))
rf_mae = float(rf_m.get("mae", float("inf")))
lr_rmse = float(lr_m.get("rmse", float("inf")))
rf_rmse = float(rf_m.get("rmse", float("inf")))
lr_r2 = float(lr_m.get("r2", -float("inf")))
rf_r2 = float(rf_m.get("r2", -float("inf")))

best_model = getattr(tm, "best_model_name", "Linear Regression" if lr_mae < rf_mae else "Random Forest Regressor")
best_is_lr = (best_model == "Linear Regression")

# ── Leakage-Free Temporal Validation Callout ──────────────────────────────────
meta = getattr(tm, "metadata", None) or {}
if meta.get("leakage_prevented"):
    tr_start, tr_end = meta.get("train_date_range", ("N/A", "N/A"))
    te_start, te_end = meta.get("test_date_range", ("N/A", "N/A"))
    st.markdown(f"""
    <div style="background:rgba(22,134,106,0.08); border-left:4px solid #16866A; border-radius:8px; padding:0.75rem 1.1rem; margin-bottom:1.2rem; font-size:0.87rem; color:#123D32;">
        🛡️ <strong>Leakage-Free Recursive Multi-Day Validation Active:</strong> Training window (<strong>{tr_start} → {tr_end}</strong>)
        and test window (<strong>{te_start} → {te_end}</strong>) are chronologically separated at <code>{meta.get('cutoff_date')}</code>.
        Imputation medians, IQR bounds, and location encodings are fit exclusively on training data, and multi-day test forecasts feed each model's own predictions back into lag features without using actual future waste quantities.
    </div>
    """, unsafe_allow_html=True)

# ── Summary Metadata Strip ────────────────────────────────────────────────────
ti1, ti2, ti3, ti4 = st.columns(4)
total_samples = len(getattr(tm, "X_train", [])) + len(getattr(tm, "X_test", []))
test_samples = len(getattr(tm, "X_test", []))

with ti1:
    st.metric("Total Evaluation Samples", f"{total_samples:,}")
with ti2:
    st.metric("Out-of-Sample Test Size", f"{test_samples:,} records")
with ti3:
    st.metric("RF Hyperparameters", f"{cfg_trees} trees · depth {cfg_depth}")
with ti4:
    st.metric("Lower-MAE Model", "🔵 Linear Reg" if best_is_lr else "🌲 Random Forest")

st.markdown("---")

# ── Primary Metrics Table ─────────────────────────────────────────────────────
st.markdown("### 📊 Primary Benchmark: Recursive Multi-Day Forecast (Zero Future Actuals)")


def format_cell(val: float, is_better: bool) -> str:
    color = "#16866A" if is_better else "#E05252"
    badge = "✓ Better" if is_better else ""
    return f'<span style="color:{color}; font-weight:700;">{val:.3f}</span> <small style="color:{color};">{badge}</small>'


table_html = f"""
<table class="eco-table">
    <thead>
        <tr>
            <th>Evaluation Metric</th>
            <th>Linear Regression</th>
            <th>Random Forest Regressor</th>
            <th>Better Model (Actual)</th>
            <th>Difference</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td><strong>Mean Absolute Error (MAE)</strong></td>
            <td>{format_cell(lr_mae, lr_mae <= rf_mae)}</td>
            <td>{format_cell(rf_mae, rf_mae < lr_mae)}</td>
            <td><strong>{'Linear Regression 🏆' if lr_mae <= rf_mae else 'Random Forest 🏆'}</strong></td>
            <td>{abs(lr_mae - rf_mae):.3f} kg</td>
        </tr>
        <tr>
            <td><strong>Root Mean Squared Error (RMSE)</strong></td>
            <td>{format_cell(lr_rmse, lr_rmse <= rf_rmse)}</td>
            <td>{format_cell(rf_rmse, rf_rmse < lr_rmse)}</td>
            <td><strong>{'Linear Regression 🏆' if lr_rmse <= rf_rmse else 'Random Forest 🏆'}</strong></td>
            <td>{abs(lr_rmse - rf_rmse):.3f} kg</td>
        </tr>
        <tr>
            <td><strong>Coefficient of Determination (R²)</strong></td>
            <td>{format_cell(lr_r2, lr_r2 >= rf_r2)}</td>
            <td>{format_cell(rf_r2, rf_r2 > lr_r2)}</td>
            <td><strong>{'Linear Regression 🏆' if lr_r2 >= rf_r2 else 'Random Forest 🏆'}</strong></td>
            <td>{abs(lr_r2 - rf_r2):.3f}</td>
        </tr>
    </tbody>
</table>
<div style="font-size:0.8rem; color:#666; margin-top:0.45rem;">
    * Lower MAE/RMSE and higher R² indicate better accuracy. Winner labels are computed dynamically from actual test predictions.
</div>
"""
st.markdown(table_html, unsafe_allow_html=True)

if lr_wf and rf_wf:
    with st.expander("📐 Secondary Diagnostic: 1-Step-Ahead Walk-Forward Metrics (Next-Day Horizon)", expanded=False):
        wf_df = pd.DataFrame([
            {"Model": "Linear Regression", "1-Step MAE (kg)": lr_wf.get("mae"), "1-Step RMSE (kg)": lr_wf.get("rmse"), "1-Step R²": lr_wf.get("r2")},
            {"Model": "Random Forest Regressor", "1-Step MAE (kg)": rf_wf.get("mae"), "1-Step RMSE (kg)": rf_wf.get("rmse"), "1-Step R²": rf_wf.get("r2")},
        ])
        st.dataframe(wf_df, width="stretch", hide_index=True)
        st.caption("1-step walk-forward evaluates next-day accuracy assuming yesterday's actual waste (< date t) is observed before forecasting day t.")

# ── Cached Diagnostic Plots ───────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("### 📉 Actual vs. Predicted Waste Scatter Plot (Recursive Multi-Day Test)")
st.markdown(
    "Points closer to the dashed 45° diagonal line indicate closer agreement between out-of-sample recursive predictions and observed ground truth."
)

try:
    if "actuals" in lr_m and "predictions" in lr_m and "predictions" in rf_m:
        y_test_arr = np.asarray(lr_m["actuals"], dtype=float)
        lr_preds = np.asarray(lr_m["predictions"], dtype=float)
        rf_preds = np.asarray(rf_m["predictions"], dtype=float)
        feat_names = tuple(tm.feature_cols or [])
        feat_imps = tuple(float(x) for x in tm.rf_model.feature_importances_) if getattr(tm, "rf_model", None) else ()
        perf_cache_key = f"{dataset_key}|{cfg_trees}|{cfg_depth}|{cfg_split}"

        fig_scatter, fig_r1, fig_r2, fig_imp = _build_perf_charts_cached(
            perf_cache_key, y_test_arr, lr_preds, rf_preds, feat_names, feat_imps
        )

        st.plotly_chart(fig_scatter, width="stretch", config={"displaylogo": False})

        st.markdown("---")
        st.markdown("### 📐 Model Residual Distributions (Actual − Predicted)")
        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.plotly_chart(fig_r1, width="stretch", config={"displaylogo": False})
        with col_res2:
            st.plotly_chart(fig_r2, width="stretch", config={"displaylogo": False})

        if fig_imp is not None:
            st.markdown("---")
            st.markdown("### 🌲 Random Forest Feature Importance Analysis")
            st.plotly_chart(fig_imp, width="stretch", config={"displaylogo": False})

        st.markdown("---")
        st.markdown("### 🏆 Empirical Model Evaluation Verdict")
        winner_mae = lr_mae if best_is_lr else rf_mae
        winner_rmse = lr_rmse if best_is_lr else rf_rmse
        winner_r2 = lr_r2 if best_is_lr else rf_r2
        winner_icon = "🔵 🏆" if best_is_lr else "🌲 🏆"
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #123D32 0%, #16866A 100%); border-radius:16px; padding:2rem; color:#FFFFFF; box-shadow:0 8px 32px rgba(18,61,50,0.2);">
            <div style="font-size:2.4rem; margin-bottom:0.3rem;">{winner_icon}</div>
            <h2 style="margin:0 0 0.5rem; color:#FFFFFF;">Best Performing Model on Test Set: {best_model}</h2>
            <p style="font-size:1rem; opacity:0.92; max-width:720px; line-height:1.6;">
                On the leakage-free recursive multi-day test window, <strong>{best_model}</strong> achieved the lower Mean Absolute Error
                of <strong>{winner_mae:.3f} kg</strong> (RMSE: <strong>{winner_rmse:.3f} kg</strong>, R²: <strong>{winner_r2:.3f}</strong>).
                Model selection is computed strictly from empirical out-of-sample test metrics on the active dataset.
            </p>
        </div>
        """, unsafe_allow_html=True)

except Exception as exc:
    st.error(f"Error computing performance visualizations: {exc}")
