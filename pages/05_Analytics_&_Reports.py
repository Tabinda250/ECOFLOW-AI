"""
pages/05_Analytics_&_Reports.py
EcoFlow AI — Analytics & Reports Module (lazy segmented sections & on-demand reports)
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
    get_time_series_section_cached,
    get_location_section_cached,
)
from modules.report_generator import generate_csv_report, generate_pdf_report
from config.settings import COLORS, LOCATION_COLORS


@st.cache_data(show_spinner=False, max_entries=16)
def _build_time_bar_fig(_t_data: pd.DataFrame, x_c: str, y_c: str, chart_title: str, cache_key: str):
    _ = cache_key
    fig = px.bar(
        _t_data,
        x=x_c,
        y=y_c,
        color_discrete_sequence=[COLORS["secondary"]],
        labels={y_c: "Total Waste (kg)", x_c: "Period"},
        title=chart_title,
    )
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="#E8EDE4"),
    )
    return fig


@st.cache_data(show_spinner=False, max_entries=16)
def _build_dow_fig(_dow_df: pd.DataFrame, dataset_key: str):
    _ = dataset_key
    fig = px.line(
        _dow_df,
        x="day_name",
        y="waste_quantity_kg",
        markers=True,
        color_discrete_sequence=[COLORS["primary"]],
        labels={"waste_quantity_kg": "Average (kg)", "day_name": "Day"},
    )
    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(gridcolor="#E8EDE4"),
    )
    return fig


@st.cache_data(show_spinner=False, max_entries=16)
def _build_loc_charts(_loc_stats: pd.DataFrame, _pivot_loc: pd.DataFrame, dataset_key: str):
    _ = dataset_key
    fig_comp = go.Figure()
    fig_comp.add_trace(go.Bar(
        name="Daily Average (kg)",
        x=_loc_stats["location"],
        y=_loc_stats["mean"],
        marker_color=COLORS["secondary"],
    ))
    fig_comp.add_trace(go.Bar(
        name="Peak Day Recorded (kg)",
        x=_loc_stats["location"],
        y=_loc_stats["max"],
        marker_color=COLORS["accent"],
    ))
    fig_comp.update_layout(
        barmode="group",
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(gridcolor="#E8EDE4"),
    )

    fig_pie = px.pie(
        _loc_stats,
        names="location",
        values="sum",
        color="location",
        color_discrete_map=LOCATION_COLORS,
        hole=0.4,
    )
    fig_pie.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
    )

    loc_cols = [c for c in _pivot_loc.columns if c != "date"]
    fig_multi = px.line(
        _pivot_loc,
        x="date",
        y=loc_cols,
        color_discrete_map=LOCATION_COLORS,
        labels={"value": "Waste (kg)", "date": "Date", "variable": "Hub"},
    )
    fig_multi.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(gridcolor="#E8EDE4"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig_comp, fig_pie, fig_multi


init_page("Analytics & Reports", "📈")

render_header(
    "Analytics & Reports",
    "Deep-dive time-series waste metrics, comparative distributions, predictive assessments, and exportable CSV/PDF reports."
)

raw_df = st.session_state.get("dataset")
if raw_df is None or raw_df.empty:
    st.warning("⚠️ No dataset loaded. Please navigate to **Dataset Management** to load data.")
    st.stop()

settings = get_settings()
high_thresh = float(settings["high_priority_threshold_kg"])
med_thresh = float(settings["medium_priority_threshold_kg"])

dataset_key = get_dataset_key(raw_df)
df = get_normalized_dataset(raw_df, dataset_key)
if df.empty:
    st.warning("⚠️ Active dataset has no valid numeric waste rows with parseable dates.")
    st.stop()

# ── Lazy Section Navigation (only computes & renders the active section) ──────
SECTIONS = [
    "📅 Time-Series Analytics",
    "📍 Location Intelligence",
    "🤖 Model & Route Benchmark",
    "📥 Downloadable Reports",
]
active_section = st.segmented_control(
    "Analytics Section",
    options=SECTIONS,
    default=SECTIONS[0],
    selection_mode="single",
    required=True,
    key="analytics_section_nav",
    label_visibility="collapsed",
    width="stretch",
) or SECTIONS[0]

st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

# ── Section 1: Time Series ────────────────────────────────────────────────────
if active_section == SECTIONS[0]:
    st.markdown("### Historical Waste Accumulation Over Time")
    granularity = st.radio(
        "Temporal Aggregation",
        ["Daily", "Weekly", "Monthly"],
        horizontal=True,
        key="analytics_granularity",
    )

    ts_bundle = get_time_series_section_cached(df, dataset_key, granularity)
    if granularity == "Daily":
        x_c, y_c, chart_title = "date", "waste_quantity_kg", "Daily Campus Waste Generation (kg)"
    elif granularity == "Weekly":
        x_c, y_c, chart_title = "week", "waste_quantity_kg", "Weekly Aggregated Waste Generation (kg)"
    else:
        x_c, y_c, chart_title = "month_period", "waste_quantity_kg", "Monthly Campus Waste Generation (kg)"

    st.plotly_chart(
        _build_time_bar_fig(ts_bundle["series_df"], x_c, y_c, chart_title, f"{dataset_key}|{granularity}"),
        width="stretch",
        config={"displaylogo": False},
    )

    col_sub1, col_sub2 = st.columns(2)
    with col_sub1:
        st.markdown("#### Weekly Day-of-Week Pattern")
        st.plotly_chart(_build_dow_fig(ts_bundle["dow"], dataset_key), width="stretch", config={"displaylogo": False})

    with col_sub2:
        st.markdown("#### Peak Recorded Waste Days")
        st.dataframe(ts_bundle["top_days"], width="stretch", hide_index=True)

# ── Section 2: Location Intelligence (Calculated ONLY when selected) ──────────
elif active_section == SECTIONS[1]:
    st.markdown("### Location-Wise Accumulation & Distribution")
    loc_bundle = get_location_section_cached(df, dataset_key)
    fig_loc_comp, fig_loc_pie, fig_multi = _build_loc_charts(
        loc_bundle["loc_stats"], loc_bundle["pivot_loc"], dataset_key
    )

    col_l1, col_l2 = st.columns([3, 2])
    with col_l1:
        st.markdown("#### Average vs. Peak Waste per Location")
        st.plotly_chart(fig_loc_comp, width="stretch", config={"displaylogo": False})

    with col_l2:
        st.markdown("#### Waste Volume Share")
        st.plotly_chart(fig_loc_pie, width="stretch", config={"displaylogo": False})

    st.markdown("#### Multi-Location Time Series Comparison")
    st.plotly_chart(fig_multi, width="stretch", config={"displaylogo": False})

# ── Section 3: Model & Route Benchmark (Calculated ONLY when selected) ────────
elif active_section == SECTIONS[2]:
    st.markdown("### Algorithmic Benchmarks: Machine Learning & Logistics")

    col_bench1, col_bench2 = st.columns(2)

    with col_bench1:
        st.markdown("#### Machine Learning Error Metrics (Recursive Multi-Day Test)")
        trained_models = st.session_state.get("trained_models")
        if trained_models and getattr(trained_models, "lr_metrics", None) and getattr(trained_models, "rf_metrics", None):
            lr_m = trained_models.lr_metrics
            rf_m = trained_models.rf_metrics
            lr_wins = float(lr_m["mae"]) < float(rf_m["mae"])
            metrics_df = pd.DataFrame([
                {
                    "Algorithm": "Linear Regression 🏆" if lr_wins else "Linear Regression",
                    "MAE (kg)": lr_m["mae"],
                    "RMSE (kg)": lr_m["rmse"],
                    "R² Score": lr_m["r2"],
                },
                {
                    "Algorithm": "Random Forest Regressor" if lr_wins else "Random Forest Regressor 🏆",
                    "MAE (kg)": rf_m["mae"],
                    "RMSE (kg)": rf_m["rmse"],
                    "R² Score": rf_m["r2"],
                },
            ])
            st.dataframe(metrics_df, width="stretch", hide_index=True)

            fig_metrics = px.bar(
                metrics_df,
                x="Algorithm",
                y=["MAE (kg)", "RMSE (kg)"],
                barmode="group",
                color_discrete_sequence=[COLORS["secondary"], COLORS["accent"]],
                title="Model Error Comparison (Lower is Better)",
            )
            fig_metrics.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=30, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_metrics, width="stretch", config={"displaylogo": False})
        else:
            st.info("Train predictive models in **Waste Prediction** or **Model Performance** to view comparative metrics.")

    with col_bench2:
        st.markdown("#### Route Optimizer Efficiency Benchmark")
        route_res = st.session_state.get("route_results", {}) or {}
        if route_res and "optimized_distance_km" in route_res:
            orig = float(route_res["original_distance_km"])
            opt = float(route_res["optimized_distance_km"])
            pct = float(route_res["percentage_reduction"])
            solver_label = route_res.get("solver_used", "Optimized Route")

            route_bench_df = pd.DataFrame([
                {"Routing Strategy": "Original Sequential Tour", "Distance (km)": orig, "Status": "Baseline"},
                {"Routing Strategy": solver_label, "Distance (km)": opt, "Status": f"-{pct:.1f}% reduction"},
            ])
            st.dataframe(route_bench_df, width="stretch", hide_index=True)

            fig_route_bar = px.bar(
                route_bench_df,
                x="Routing Strategy",
                y="Distance (km)",
                color="Routing Strategy",
                color_discrete_sequence=[COLORS["accent"], COLORS["primary"]],
                text_auto=".3f",
            )
            fig_route_bar.update_layout(
                height=260,
                showlegend=False,
                margin=dict(l=10, r=10, t=30, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_route_bar, width="stretch", config={"displaylogo": False})
        else:
            st.info("Run an optimization in **Smart Route Optimizer** to view distance comparison.")

# ── Section 4: On-Demand Downloadable Reports ─────────────────────────────────
elif active_section == SECTIONS[3]:
    st.markdown("### 📥 Download Formal Engineering & Operational Reports")
    st.markdown(
        "Reports are compiled on demand so page navigation stays fast. "
        "Each report includes active dataset summaries, actual model evaluation metrics, "
        "forecasted priority points, and route optimization plans when available."
    )

    models = st.session_state.get("trained_models")
    m_metrics = {}
    if models and getattr(models, "lr_metrics", None):
        m_metrics["Linear Regression"] = models.lr_metrics
    if models and getattr(models, "rf_metrics", None):
        m_metrics["Random Forest Regressor"] = models.rf_metrics

    route_results = st.session_state.get("route_results") or None
    preds = st.session_state.get("predictions", {}) or {}
    prio_locs = sorted(preds.items(), key=lambda x: x[1], reverse=True) if preds else None
    preds_df = (
        pd.DataFrame([{"Location": k, "Forecasted Waste (kg)": round(float(v), 2)} for k, v in prio_locs])
        if prio_locs else None
    )

    report_sig = (
        dataset_key,
        str([(k, v.get("mae"), v.get("rmse"), v.get("r2")) for k, v in m_metrics.items()]),
        str((route_results.get("optimized_distance_km"), tuple(route_results.get("optimized_route", [])))) if route_results else "none",
        str(prio_locs) if prio_locs else "none",
    )

    exp_col1, exp_col2 = st.columns(2)

    with exp_col1:
        with st.container(border=True):
            st.markdown("#### 📊 Structured CSV Report")
            st.caption("Exports summary statistics, actual ML metrics, route results (if computed), forecasts, and active dataset rows.")
            if st.button("Prepare CSV Report", type="secondary", width="stretch"):
                try:
                    csv_bytes = generate_csv_report(
                        df,
                        predictions=preds_df,
                        model_metrics=m_metrics if m_metrics else None,
                        route_results=route_results,
                    )
                    st.session_state["_last_csv_bytes"] = csv_bytes
                    st.session_state["_last_csv_sig"] = report_sig
                    st.success("✅ CSV report ready for download!")
                except Exception as exc:
                    st.error(f"CSV generation failed: {exc}")

            if "_last_csv_bytes" in st.session_state and st.session_state.get("_last_csv_sig") == report_sig:
                st.download_button(
                    label="⬇️ Download CSV Report",
                    data=st.session_state["_last_csv_bytes"],
                    file_name="ecoflow_analytics_report.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )

    with exp_col2:
        with st.container(border=True):
            st.markdown("#### 📄 Formal PDF Management Report")
            st.caption("Compiles a clean ReportLab PDF containing dataset summary, ML benchmarks, priority locations, and route plan.")
            if st.button("Generate PDF Document", type="secondary", width="stretch"):
                with st.spinner("Compiling ReportLab PDF report..."):
                    try:
                        pdf_bytes = generate_pdf_report(
                            df,
                            model_metrics=m_metrics if m_metrics else None,
                            priority_locations=prio_locs,
                            route_results=route_results,
                            high_threshold=high_thresh,
                            med_threshold=med_thresh,
                        )
                        st.session_state["_last_pdf_bytes"] = pdf_bytes
                        st.session_state["_last_pdf_sig"] = report_sig
                        st.success("✅ PDF report compiled successfully!")
                    except Exception as exc:
                        st.error(f"PDF generation failed: {exc}")

            if "_last_pdf_bytes" in st.session_state and st.session_state.get("_last_pdf_sig") == report_sig:
                st.download_button(
                    label="⬇️ Download Compiled PDF Report",
                    data=st.session_state["_last_pdf_bytes"],
                    file_name="ecoflow_management_report.pdf",
                    mime="application/pdf",
                    type="primary",
                    width="stretch",
                )
