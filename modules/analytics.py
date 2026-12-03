"""
modules/analytics.py
EcoFlow AI — optimized and cached aggregation, chart, map, and dynamic insight helpers
"""

import pandas as pd
import numpy as np
import streamlit as st
from typing import Optional, Dict, Any, Tuple


def _ensure_typed(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with parsed datetime 'date' and numeric 'waste_quantity_kg' without unnecessary copying."""
    needs_date = "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date"])
    needs_num = "waste_quantity_kg" in df.columns and not pd.api.types.is_numeric_dtype(df["waste_quantity_kg"])
    if not needs_date and not needs_num:
        return df
    out = df.copy()
    if needs_date:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if needs_num:
        out["waste_quantity_kg"] = pd.to_numeric(out["waste_quantity_kg"], errors="coerce")
    return out


@st.cache_data(show_spinner=False, max_entries=8)
def get_normalized_dataset(_df: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """Parse dates and numeric waste values once per dataset key and drop invalid rows."""
    _ = dataset_key
    if _df is None or _df.empty:
        return pd.DataFrame(columns=["date", "location", "waste_quantity_kg"])
    out = _df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["waste_quantity_kg"] = pd.to_numeric(out["waste_quantity_kg"], errors="coerce")
    if "location" in out.columns:
        out["location"] = out["location"].astype(str).str.strip()
    return out.dropna(subset=["date", "waste_quantity_kg"]).reset_index(drop=True)


def get_daily_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Total waste per day across all locations."""
    df2 = _ensure_typed(df)
    return (
        df2.groupby("date", sort=True)["waste_quantity_kg"]
        .sum()
        .reset_index()
    )


def get_weekly_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Total waste per ISO week."""
    df2 = _ensure_typed(df)
    week_series = df2["date"].dt.to_period("W").astype(str)
    return df2.groupby(week_series)["waste_quantity_kg"].sum().rename_axis("week").reset_index()


def get_monthly_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Total waste per calendar month."""
    df2 = _ensure_typed(df)
    month_series = df2["date"].dt.to_period("M").astype(str)
    return df2.groupby(month_series)["waste_quantity_kg"].sum().rename_axis("month_period").reset_index()


def get_location_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per-location aggregated statistics (mean, sum, max, min, count)."""
    df2 = _ensure_typed(df)
    return (
        df2.groupby("location")["waste_quantity_kg"]
        .agg(["mean", "sum", "max", "min", "count"])
        .reset_index()
        .round(2)
    )


def get_day_of_week_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Average waste per day of week (Monday … Sunday)."""
    df2 = _ensure_typed(df)
    dow_num = df2["date"].dt.dayofweek
    day_name = df2["date"].dt.day_name()
    return (
        df2.groupby([dow_num.rename("dow_num"), day_name.rename("day_name")])["waste_quantity_kg"]
        .mean()
        .reset_index()
        .sort_values("dow_num")
    )


def get_actual_vs_predicted(
    df: pd.DataFrame,
    predictions_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge actual waste with model predictions."""
    return pd.merge(
        df[["date", "location", "waste_quantity_kg"]],
        predictions_df,
        on=["date", "location"],
        how="inner",
    )


def get_location_trend(df: pd.DataFrame, location: str) -> pd.DataFrame:
    """Return daily waste trend for a single location."""
    df2 = _ensure_typed(df[df["location"] == location])
    return df2.sort_values("date")[["date", "waste_quantity_kg"]].reset_index(drop=True)


def get_top_waste_days(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the n highest-waste dates across all locations."""
    daily = get_daily_stats(df)
    return daily.nlargest(n, "waste_quantity_kg").reset_index(drop=True)


def get_waste_by_location_time(df: pd.DataFrame) -> pd.DataFrame:
    """Return a pivot: index=date, columns=location, values=waste_quantity_kg."""
    df2 = _ensure_typed(df)
    pivot = df2.pivot_table(
        index="date",
        columns="location",
        values="waste_quantity_kg",
        aggfunc="sum",
    )
    return pivot.sort_index()


def compute_summary_kpis(df: pd.DataFrame) -> dict:
    """Compute high-level KPIs for the dashboard without redundant passes."""
    df2 = _ensure_typed(df)
    series = df2["waste_quantity_kg"]
    daily = df2.groupby("date")["waste_quantity_kg"].sum()

    total = round(float(series.sum()), 2) if not series.empty else 0.0
    avg_day = round(float(daily.mean()), 2) if not daily.empty else 0.0
    peak = round(float(series.max()), 2) if not series.empty else 0.0
    top_loc = (
        str(df2.groupby("location")["waste_quantity_kg"].sum().idxmax())
        if not df2.empty else "N/A"
    )
    n_locs = int(df2["location"].nunique()) if "location" in df2.columns else 0
    n_days = int(daily.shape[0])

    return {
        "total_waste_kg":     total,
        "avg_daily_waste_kg": avg_day,
        "peak_waste_kg":      peak,
        "top_location":       top_loc,
        "n_locations":        n_locs,
        "n_days":             n_days,
    }


@st.cache_data(show_spinner=False, max_entries=16)
def get_dashboard_analytics_cached(
    _norm_df: pd.DataFrame,
    dataset_key: str,
    selected_loc: str = "All Locations",
    start_date_str: str = "",
    end_date_str: str = "",
) -> Dict[str, Any]:
    """
    Cached analytics bundle for Overview Dashboard & Analytics pages.
    Avoids repeating identical DataFrame filtering, grouping, and rolling means on every rerun.
    """
    _ = dataset_key
    filtered = _norm_df
    if selected_loc != "All Locations":
        filtered = filtered[filtered["location"] == selected_loc]
    if start_date_str and end_date_str:
        s_ts = pd.Timestamp(start_date_str)
        e_ts = pd.Timestamp(end_date_str)
        filtered = filtered[(filtered["date"] >= s_ts) & (filtered["date"] <= e_ts)]

    if filtered.empty:
        return {"empty": True}

    daily = get_daily_stats(filtered)
    daily["rolling_avg"] = daily["waste_quantity_kg"].rolling(7, min_periods=1).mean()
    loc_stats = get_location_stats(filtered)
    dow_stats = get_day_of_week_stats(filtered)
    kpis = compute_summary_kpis(filtered)

    return {
        "empty": False,
        "kpis": kpis,
        "daily": daily,
        "loc_stats": loc_stats,
        "dow_stats": dow_stats,
        "unique_locs": filtered["location"].unique().tolist(),
    }


@st.cache_data(show_spinner=False, max_entries=16)
def get_time_series_section_cached(_norm_df: pd.DataFrame, dataset_key: str, granularity: str = "Daily") -> Dict[str, Any]:
    """Lazy, section-scoped analytics for Time-Series section only (computes only active granularity)."""
    _ = dataset_key
    daily = get_daily_stats(_norm_df)
    if granularity == "Daily":
        series_df = daily
    elif granularity == "Weekly":
        series_df = get_weekly_stats(_norm_df)
    else:
        series_df = get_monthly_stats(_norm_df)

    dow = get_day_of_week_stats(_norm_df)
    top_days = daily.nlargest(5, "waste_quantity_kg").reset_index(drop=True)
    top_days["date"] = top_days["date"].dt.strftime("%Y-%m-%d")
    top_days = top_days.rename(columns={"date": "Date", "waste_quantity_kg": "Total Waste (kg)"})

    return {
        "series_df": series_df,
        "dow": dow,
        "top_days": top_days,
    }


@st.cache_data(show_spinner=False, max_entries=16)
def get_location_section_cached(_norm_df: pd.DataFrame, dataset_key: str) -> Dict[str, Any]:
    """Lazy, section-scoped analytics for Location Intelligence section only."""
    _ = dataset_key
    return {
        "loc_stats": get_location_stats(_norm_df),
        "pivot_loc": get_waste_by_location_time(_norm_df).reset_index(),
    }


@st.cache_data(show_spinner=False, max_entries=16)
def get_full_analytics_tables_cached(_norm_df: pd.DataFrame, dataset_key: str) -> Dict[str, Any]:
    """Cached aggregations for the Analytics & Reports page."""
    _ = dataset_key
    daily = get_daily_stats(_norm_df)
    weekly = get_weekly_stats(_norm_df)
    monthly = get_monthly_stats(_norm_df)
    dow = get_day_of_week_stats(_norm_df)
    top_days = daily.nlargest(5, "waste_quantity_kg").reset_index(drop=True)
    top_days["date"] = top_days["date"].dt.strftime("%Y-%m-%d")
    top_days = top_days.rename(columns={"date": "Date", "waste_quantity_kg": "Total Waste (kg)"})
    loc_stats = get_location_stats(_norm_df)
    pivot_loc = get_waste_by_location_time(_norm_df).reset_index()

    return {
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
        "dow": dow,
        "top_days": top_days,
        "loc_stats": loc_stats,
        "pivot_loc": pivot_loc,
    }


@st.cache_data(show_spinner=False, max_entries=16)
def _build_campus_map_cached(
    locations_tuple: Tuple[Tuple[str, float, float, float, Optional[float], str], ...],
    route_tuple: Optional[Tuple[str, ...]],
    height: int,
):
    """Cached Plotly OpenStreetMap figure builder keyed on immutable location/route tuples."""
    import plotly.graph_objects as go

    fig = go.Figure()
    is_scattermap = hasattr(go, "Scattermap")
    is_scattermapbox = hasattr(go, "Scattermapbox") and not is_scattermap

    # 1. Connect route path line if route_tuple is provided
    if route_tuple and len(route_tuple) > 1:
        loc_map = {item[0]: (item[1], item[2]) for item in locations_tuple}
        route_coords = [loc_map[n] for n in route_tuple if n in loc_map]
        if len(route_coords) > 1:
            r_lats = [c[0] for c in route_coords]
            r_lons = [c[1] for c in route_coords]
            line_kwargs = dict(
                lat=r_lats, lon=r_lons,
                mode="lines",
                line=dict(width=3.5, color="#16866A"),
                name="Optimized Collection Tour",
                hoverinfo="none",
            )
            if is_scattermap:
                fig.add_trace(go.Scattermap(**line_kwargs))
            elif is_scattermapbox:
                fig.add_trace(go.Scattermapbox(**line_kwargs))
            else:
                fig.add_trace(go.Scattergeo(**line_kwargs))

    # 2. Priority markers
    prio_colors = {"High": "#E05252", "Medium": "#E09332", "Normal": "#16866A"}
    prio_sizes = {"High": 16, "Medium": 13, "Normal": 10}

    stop_indices = {}
    if route_tuple:
        for idx, name in enumerate(route_tuple):
            if name not in stop_indices:
                stop_indices[name] = idx + 1

    for prio_level in ("High", "Medium", "Normal"):
        sub_locs = [item for item in locations_tuple if item[5] == prio_level]
        if not sub_locs:
            continue
        lats = [item[1] for item in sub_locs]
        lons = [item[2] for item in sub_locs]
        hover_texts = []
        labels = []
        for name, lat, lon, avg_w, pred_w, _ in sub_locs:
            s_num = f"Stop #{stop_indices[name]} · " if name in stop_indices else ""
            labels.append(f"{s_num}{name}")
            pred_str = f"{pred_w:.2f} kg" if pred_w is not None else "Not forecasted yet"
            hover_texts.append(
                f"<b>{s_num}{name}</b><br>"
                f"Priority: <b>{prio_level}</b><br>"
                f"Historical Daily Avg: {avg_w:.1f} kg<br>"
                f"ML Forecast: {pred_str}<br>"
                f"Demo Coordinates: ({lat:.4f}, {lon:.4f})"
            )

        kwargs = dict(
            lat=lats, lon=lons,
            mode="markers+text",
            marker=dict(size=prio_sizes[prio_level], color=prio_colors[prio_level]),
            text=labels,
            textposition="top center",
            hovertext=hover_texts,
            hoverinfo="text",
            name=f"{prio_level} Priority",
        )
        if is_scattermap:
            fig.add_trace(go.Scattermap(**kwargs))
        elif is_scattermapbox:
            fig.add_trace(go.Scattermapbox(**kwargs))
        else:
            fig.add_trace(go.Scattergeo(**kwargs))

    all_lats = [item[1] for item in locations_tuple]
    all_lons = [item[2] for item in locations_tuple]
    c_lat = float(np.mean(all_lats)) if all_lats else 12.9716
    c_lon = float(np.mean(all_lons)) if all_lons else 77.5946

    layout_update = dict(
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if is_scattermap:
        layout_update["map"] = dict(style="open-street-map", center=dict(lat=c_lat, lon=c_lon), zoom=15)
    elif is_scattermapbox:
        layout_update["mapbox"] = dict(style="open-street-map", center=dict(lat=c_lat, lon=c_lon), zoom=15)
    else:
        layout_update["geo"] = dict(center=dict(lat=c_lat, lon=c_lon), projection_scale=600)

    fig.update_layout(**layout_update)
    return fig


def build_campus_map(locations_data: list, route_order: Optional[list] = None, height: int = 460):
    """Generate (or return cached) interactive Plotly map displaying campus collection points."""
    locs_tuple = tuple(
        (
            str(d["name"]),
            round(float(d["lat"]), 6),
            round(float(d["lon"]), 6),
            round(float(d.get("avg_waste", 0.0)), 2),
            round(float(d["pred_waste"]), 2) if d.get("pred_waste") is not None else None,
            str(d.get("priority", "Normal")),
        )
        for d in locations_data
        if "lat" in d and "lon" in d
    )
    route_tuple = tuple(str(x) for x in route_order) if route_order else None
    return _build_campus_map_cached(locs_tuple, route_tuple, int(height))


def generate_ai_insights(
    df: pd.DataFrame,
    trained_models=None,
    route_results=None,
    high_threshold: float = 12.0,
    precomputed_loc_stats: Optional[pd.DataFrame] = None,
    precomputed_dow: Optional[pd.DataFrame] = None,
    precomputed_total_waste: Optional[float] = None,
) -> list:
    """
    Generate dynamic, data-driven operational insights calculated directly from active application data.
    Accepts optional precomputed aggregations to avoid duplicate groupby passes.
    """
    insights = []
    if df is None or df.empty:
        return insights

    if precomputed_loc_stats is not None and precomputed_dow is not None and precomputed_total_waste is not None:
        loc_stats = precomputed_loc_stats
        dow = precomputed_dow
        total_waste = float(precomputed_total_waste)
    else:
        df_calc = _ensure_typed(df).dropna(subset=["waste_quantity_kg", "date"])
        if df_calc.empty:
            return insights
        loc_stats = get_location_stats(df_calc)
        dow = get_day_of_week_stats(df_calc)
        total_waste = float(df_calc["waste_quantity_kg"].sum())

    # 1. Top Waste Generator
    if not loc_stats.empty:
        top_row = loc_stats.sort_values("sum", ascending=False).iloc[0]
        pct_share = (float(top_row["sum"]) / total_waste * 100.0) if total_waste > 0 else 0.0
        insights.append({
            "category": "Facility Hotspot",
            "title": f"Primary Waste Hub: {top_row['location']}",
            "text": (
                f"<strong>{top_row['location']}</strong> accounts for <strong>{pct_share:.1f}%</strong> "
                f"({top_row['sum']:,.1f} kg) of recorded waste, averaging <strong>{top_row['mean']:.1f} kg/day</strong>."
            ),
            "icon": "🔥",
            "urgency": "High"
        })

    # 2. Urgent Collection Priority
    if not loc_stats.empty:
        urgent_locs = loc_stats[loc_stats["mean"] >= float(high_threshold)].sort_values("mean", ascending=False)
        if not urgent_locs.empty:
            urgent_names = urgent_locs["location"].tolist()
            msg = (
                f"Hubs exceeding the {high_threshold:.1f} kg/day threshold for priority dispatch: "
                f"<strong>{', '.join(urgent_names)}</strong>."
            )
        else:
            top_name = loc_stats.sort_values("mean", ascending=False).iloc[0]["location"]
            msg = (
                f"No location currently averages above {high_threshold:.1f} kg/day. "
                f"Highest-volume point is <strong>{top_name}</strong>."
            )
        insights.append({
            "category": "Dispatch Priority",
            "title": "Collection Priority Overview",
            "text": msg,
            "icon": "🚨",
            "urgency": "High" if not urgent_locs.empty else "Normal"
        })

    # 3. Temporal & Day-of-Week Trends
    if not dow.empty:
        peak_day_row = dow.sort_values("waste_quantity_kg", ascending=False).iloc[0]
        min_day_row = dow.sort_values("waste_quantity_kg", ascending=True).iloc[0]
        insights.append({
            "category": "Temporal Pattern",
            "title": f"Peak Accumulation on {peak_day_row['day_name']}",
            "text": (
                f"Average waste peaks on <strong>{peak_day_row['day_name']}</strong> "
                f"(<strong>{peak_day_row['waste_quantity_kg']:.1f} kg</strong>) and is lowest on "
                f"<strong>{min_day_row['day_name']}</strong> (<strong>{min_day_row['waste_quantity_kg']:.1f} kg</strong>)."
            ),
            "icon": "📅",
            "urgency": "Medium"
        })

    # 4. Model Performance Benchmark (Strictly Empirical)
    if trained_models and getattr(trained_models, "rf_metrics", None) and getattr(trained_models, "lr_metrics", None):
        rf_mae = float(trained_models.rf_metrics.get("mae", 0.0))
        lr_mae = float(trained_models.lr_metrics.get("mae", 0.0))
        better = "Linear Regression" if lr_mae < rf_mae else "Random Forest Regressor"
        diff = abs(lr_mae - rf_mae)
        insights.append({
            "category": "Machine Learning",
            "title": f"Test-Set Leader: {better}",
            "text": (
                f"On leakage-free recursive multi-day evaluation, <strong>{better}</strong> achieved a lower MAE "
                f"by <strong>{diff:.3f} kg</strong> (LR: {lr_mae:.3f} kg vs. RF: {rf_mae:.3f} kg)."
            ),
            "icon": "🤖",
            "urgency": "Normal"
        })
    else:
        insights.append({
            "category": "Machine Learning",
            "title": "Dual-Model Forecasting Ready",
            "text": "Visit <strong>Waste Prediction</strong> or <strong>Model Performance</strong> to train Linear Regression and Random Forest on the active dataset.",
            "icon": "🤖",
            "urgency": "Normal"
        })

    # 5. Route Logistics Optimization (Honest Solver Attribution)
    if route_results and "optimized_distance_km" in route_results:
        saved_km = float(route_results.get("distance_saved_km", 0.0))
        pct_red = float(route_results.get("percentage_reduction", 0.0))
        solver_used = route_results.get("solver_used", "Route Optimizer")
        solver_type = route_results.get("solver_type", "ortools")
        if solver_type == "direct_roundtrip":
            title_txt = "Direct Two-Location Round Trip"
            body_txt = (
                f"Only two locations are selected ({route_results['optimized_distance_km']:.3f} km straight-line round trip). "
                f"Select 3+ locations to run Google OR-Tools TSP optimization."
            )
        else:
            title_txt = f"Estimated Route Reduction: {pct_red:.1f}%"
            body_txt = (
                f"<strong>{solver_used}</strong> reduced straight-line Haversine tour length by "
                f"<strong>{saved_km:.3f} km</strong> ({pct_red:.1f}% reduction vs. sequential order)."
            )
        insights.append({
            "category": "Logistics & Fleet",
            "title": title_txt,
            "text": body_txt,
            "icon": "🚛",
            "urgency": "Normal"
        })
    else:
        insights.append({
            "category": "Logistics & Fleet",
            "title": "TSP Route Optimization Ready",
            "text": "Run <strong>Smart Route Optimizer</strong> to solve the campus TSP tour with Google OR-Tools and compute estimated Haversine distance savings.",
            "icon": "🚛",
            "urgency": "Normal"
        })

    return insights
