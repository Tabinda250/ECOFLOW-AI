"""
pages/01_Overview_Dashboard.py
EcoFlow AI — Overview Dashboard (cached analytics & Plotly figures)
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.ui_helper import init_page, render_header, get_settings, get_dataset_key
from modules.analytics import (
    get_normalized_dataset,
    get_dashboard_analytics_cached,
    generate_ai_insights,
    build_campus_map,
)
from config.settings import COLORS, LOCATION_COLORS, LOCATION_COORDS


@st.cache_data(show_spinner=False, max_entries=16)
def _build_trend_fig(_daily: pd.DataFrame, cache_key: str):
    _ = cache_key
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=_daily["date"],
        y=_daily["waste_quantity_kg"],
        mode="lines",
        name="Daily Actual Waste (kg)",
        line=dict(color=COLORS["secondary"], width=2),
        fill="tozeroy",
        fillcolor="rgba(22, 134, 106, 0.12)",
    ))
    fig.add_trace(go.Scatter(
        x=_daily["date"],
        y=_daily["rolling_avg"],
        mode="lines",
        name="7-Day Moving Average",
        line=dict(color=COLORS["accent"], width=2.5, dash="dash"),
    ))
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="#E8EDE4", title="Waste (kg)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


@st.cache_data(show_spinner=False, max_entries=16)
def _build_donut_fig(_loc_stats: pd.DataFrame, cache_key: str):
    _ = cache_key
    fig = px.pie(
        _loc_stats,
        names="location",
        values="sum",
        color="location",
        color_discrete_map=LOCATION_COLORS,
        hole=0.45,
    )
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(font=dict(size=11), orientation="v"),
    )
    return fig


init_page("Overview Dashboard", "📊")

render_header(
    "Overview Dashboard",
    "Campus waste telemetry, predictive accumulation metrics, interactive map intelligence, and data-driven insights."
)

is_custom = st.session_state.get("is_custom_dataset", False)
src_txt = "Custom Uploaded Telemetry" if is_custom else "Bundled Synthetic Demonstration Dataset (Academic Simulation)"
st.caption(f"📁 **Active Data Stream:** {src_txt}")

raw_df = st.session_state.get("dataset")
if raw_df is None or raw_df.empty:
    st.warning("⚠️ No dataset loaded. Please navigate to **Dataset Management** to load the synthetic demo data or upload a file.")
    st.stop()

settings = get_settings()
high_thresh = float(settings["high_priority_threshold_kg"])
med_thresh = float(settings["medium_priority_threshold_kg"])

dataset_key = get_dataset_key(raw_df)
norm_df = get_normalized_dataset(raw_df, dataset_key)
if norm_df.empty:
    st.warning("⚠️ Active dataset has no valid numeric waste rows with parseable dates.")
    st.stop()

# ── Filter Controls ───────────────────────────────────────────────────────────
f_col1, f_col2, f_col3 = st.columns([2, 2, 1])
with f_col1:
    all_locs = ["All Locations"] + sorted(norm_df["location"].unique().tolist())
    selected_loc = st.selectbox("Filter by Location", all_locs, index=0, key="ov_loc_filter")
with f_col2:
    min_date = norm_df["date"].min().date()
    max_date = norm_df["date"].max().date()
    date_range = st.date_input(
        "Filter by Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="ov_date_filter",
    )
with f_col3:
    st.write("")
    st.write("")
    if st.button("Reset Filters", width="stretch"):
        st.session_state.pop("ov_loc_filter", None)
        st.session_state.pop("ov_date_filter", None)
        st.rerun()

start_str = end_str = ""
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_str = date_range[0].isoformat()
    end_str = date_range[1].isoformat()

bundle = get_dashboard_analytics_cached(norm_df, dataset_key, selected_loc, start_str, end_str)
if bundle.get("empty"):
    st.info("No records found for the selected filters.")
    st.stop()

kpis = bundle["kpis"]
daily = bundle["daily"]
loc_stats = bundle["loc_stats"]
dow_stats = bundle["dow_stats"]
unique_locs = bundle["unique_locs"]
chart_cache_key = f"{dataset_key}|{selected_loc}|{start_str}|{end_str}"

# ── KPI Cards ─────────────────────────────────────────────────────────────────
route_res = st.session_state.get("route_results", {}) or {}
dist_saved = float(route_res.get("distance_saved_km", 0.0)) if "optimized_distance_km" in route_res else 0.0
route_solver_caption = (
    route_res.get("solver_used", "Route Optimizer")
    if "optimized_distance_km" in route_res
    else "Run Smart Route Optimizer to compute"
)

trained_models = st.session_state.get("trained_models")
predictions = st.session_state.get("predictions", {}) or {}
high_prio_count = int((loc_stats["mean"] >= high_thresh).sum())
loc_mean_map = dict(zip(loc_stats["location"], loc_stats["mean"]))

if predictions:
    daily_proj = sum(
        float(predictions[loc]) if loc in predictions else float(loc_mean_map.get(loc, 0.0))
        for loc in unique_locs
    )
    predicted_7d = daily_proj * 7.0
else:
    predicted_7d = kpis["avg_daily_waste_kg"] * 7.0

if trained_models and getattr(trained_models, "is_trained", False):
    best_key = getattr(trained_models, "best_model_key", "rf")
    best_name = getattr(trained_models, "best_model_name", "Model")
    best_metrics = trained_models.lr_metrics if best_key == "lr" else trained_models.rf_metrics
    best_mae = float(best_metrics.get("mae", 0.0)) if best_metrics else 0.0
    acc_text = f"{best_name} (MAE: {best_mae:.2f} kg)"
else:
    acc_text = "Historical Daily Avg Baseline"

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Waste Generated</div>
        <div class="metric-value">{kpis['total_waste_kg']:,.1f} kg</div>
        <div class="metric-delta">Across {kpis['n_locations']} tracked collection points</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Projected 7-Day Load</div>
        <div class="metric-value">{predicted_7d:,.1f} kg</div>
        <div class="metric-delta">{acc_text}</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">High-Priority Locations</div>
        <div class="metric-value">{high_prio_count} <span style="font-size:1rem; color:#E05252;">Urgent</span></div>
        <div class="metric-delta">Threshold: &ge; {high_thresh:.1f} kg daily avg</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Est. Distance Saved</div>
        <div class="metric-value" style="color:#16866A;">{dist_saved:.3f} km</div>
        <div class="metric-delta">{route_solver_caption}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Trend Charts Row (Cached Plotly Figures) ──────────────────────────────────
col_chart1, col_chart2 = st.columns([3, 2])

with col_chart1:
    st.markdown("### 📈 Waste Generation Trend")
    st.plotly_chart(_build_trend_fig(daily, chart_cache_key), width="stretch", config={"displaylogo": False})

with col_chart2:
    st.markdown("### 🥧 Waste Distribution by Location")
    st.plotly_chart(_build_donut_fig(loc_stats, chart_cache_key), width="stretch", config={"displaylogo": False})

# ── Interactive Smart Campus Map Section ──────────────────────────────────────
st.markdown("---")
st.markdown("### 🗺️ Interactive Smart Campus Waste Map (Simulated Demo Coordinates)")
st.markdown(
    f"Collection points color-coded by configured priority thresholds: "
    f"<span style='color:#E05252; font-weight:700;'>🔴 High (&ge;{high_thresh:.1f} kg)</span> &nbsp;|&nbsp; "
    f"<span style='color:#E09332; font-weight:700;'>🟡 Medium ({med_thresh:.1f}–{high_thresh:.1f} kg)</span> &nbsp;|&nbsp; "
    f"<span style='color:#16866A; font-weight:700;'>🟢 Normal (&lt;{med_thresh:.1f} kg)</span>",
    unsafe_allow_html=True
)

coords_dict = st.session_state.get("location_coords", LOCATION_COORDS)
map_locs = []
for loc in unique_locs:
    if loc in coords_dict:
        mean_v = float(loc_mean_map.get(loc, 0.0))
        pred_v = float(predictions[loc]) if loc in predictions else None
        ref_v = pred_v if pred_v is not None else mean_v
        prio = "High" if ref_v >= high_thresh else ("Medium" if ref_v >= med_thresh else "Normal")
        map_locs.append({
            "name": loc,
            "lat": coords_dict[loc][0],
            "lon": coords_dict[loc][1],
            "avg_waste": mean_v,
            "pred_waste": pred_v,
            "priority": prio,
        })

if map_locs:
    opt_route = route_res.get("optimized_route") if route_res else None
    campus_map_fig = build_campus_map(map_locs, route_order=opt_route, height=420)
    st.plotly_chart(campus_map_fig, width="stretch", config={"displaylogo": False})

# ── Priority Table & Dynamic AI Insights ──────────────────────────────────────
st.markdown("---")
col_bottom1, col_bottom2 = st.columns([3, 2.5])

with col_bottom1:
    st.markdown("### 🚨 Collection Priority Ranking")
    prio_df = loc_stats.copy()
    prio_df["ML Forecast (kg)"] = prio_df["location"].apply(
        lambda l: f"{float(predictions[l]):.2f}" if l in predictions else "Not forecasted"
    )
    prio_df["Priority Level"] = prio_df["mean"].apply(
        lambda v: "🔴 High" if v >= high_thresh else ("🟡 Medium" if v >= med_thresh else "🟢 Normal")
    )
    prio_df = prio_df.sort_values("mean", ascending=False)
    prio_display = prio_df.rename(columns={
        "location": "Location Name",
        "mean": "Daily Avg (kg)",
        "sum": "Total Generated (kg)",
        "max": "Peak Recorded (kg)",
    })
    st.dataframe(
        prio_display[["Location Name", "Priority Level", "Daily Avg (kg)", "ML Forecast (kg)", "Peak Recorded (kg)", "Total Generated (kg)"]],
        width="stretch",
        hide_index=True,
    )

with col_bottom2:
    st.markdown("### 💡 Data-Driven Operational Insights")
    insights = generate_ai_insights(
        norm_df,
        trained_models=trained_models,
        route_results=route_res if route_res else None,
        high_threshold=high_thresh,
        precomputed_loc_stats=loc_stats,
        precomputed_dow=dow_stats,
        precomputed_total_waste=kpis["total_waste_kg"],
    )

    for ins in insights:
        border_c = "#E05252" if ins["urgency"] == "High" else ("#C5A66A" if ins["urgency"] == "Medium" else "#16866A")
        st.markdown(f"""
        <div style="background:#FFFFFF; border-radius:10px; padding:0.9rem 1.1rem; border-left:4px solid {border_c}; box-shadow:0 1px 4px rgba(0,0,0,0.06); margin-bottom:0.7rem;">
            <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.2rem;">
                <strong style="color:#123D32; font-size:0.92rem;">{ins['icon']} {ins['title']}</strong>
                <span style="font-size:0.72rem; color:{border_c}; font-weight:700; text-transform:uppercase;">{ins['category']}</span>
            </div>
            <div style="font-size:0.84rem; color:#444; line-height:1.45;">{ins['text']}</div>
        </div>
        """, unsafe_allow_html=True)
