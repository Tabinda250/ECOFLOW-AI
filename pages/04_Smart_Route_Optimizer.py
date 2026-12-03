"""
pages/04_Smart_Route_Optimizer.py
EcoFlow AI — Smart Route Optimizer Module (cached Haversine & fast OR-Tools TSP)
"""

import streamlit as st
import pandas as pd
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.ui_helper import init_page, render_header, get_settings, get_dataset_key
from modules.route_optimizer import (
    ORTOOLS_AVAILABLE,
    ORTOOLS_VERSION,
    solve_route_cached,
)
from modules.analytics import get_normalized_dataset, build_campus_map
from config.settings import LOCATIONS, LOCATION_COORDS


@st.cache_data(show_spinner=False, max_entries=16)
def _get_hist_means(_norm_df: pd.DataFrame, dataset_key: str) -> dict:
    _ = dataset_key
    if _norm_df.empty:
        return {}
    return _norm_df.groupby("location")["waste_quantity_kg"].mean().dropna().to_dict()


init_page("Smart Route Optimizer", "🚛")

render_header(
    "Smart Route Optimizer",
    "Google OR-Tools TSP optimization minimizing straight-line transit distance across prioritized campus collection points."
)

settings = get_settings()
high_thresh = float(settings["high_priority_threshold_kg"])
med_thresh = float(settings["medium_priority_threshold_kg"])
fuel_cost_per_km = float(settings["fuel_cost_per_km"])
fs_strategy = str(settings["ortools_first_solution"])
ls_meta = str(settings["ortools_metaheuristic"])
solver_time_limit = int(settings["ortools_time_limit_sec"])

active_locs = st.session_state.get("locations", LOCATIONS)
coords_dict = st.session_state.get("location_coords", LOCATION_COORDS)
predictions = st.session_state.get("predictions", {}) or {}
df_active = st.session_state.get("dataset")

hist_means = {}
if df_active is not None and not df_active.empty:
    dkey = get_dataset_key(df_active)
    norm_df = get_normalized_dataset(df_active, dkey)
    hist_means = _get_hist_means(norm_df, dkey)

# ── Route Configuration ───────────────────────────────────────────────────────
st.markdown("### 🗺️ Route Configuration & Priority Selection")
st.markdown(
    "Select the active collection hubs, starting depot, and minimum waste filter. "
    "Locations forecasted in the **Waste Prediction** module automatically update priority weights here."
)

col_cfg1, col_cfg2, col_cfg3 = st.columns([2.2, 1.3, 1.2])

with col_cfg1:
    selected_locs = st.multiselect(
        "Collection Locations to Include in Route",
        options=active_locs,
        default=active_locs,
        key="route_selected_locs",
        help="Select at least 3 locations for Google OR-Tools TSP optimization (2 locations produce a direct round trip)."
    )

with col_cfg2:
    depot_options = selected_locs if selected_locs else active_locs
    selected_depot = st.selectbox(
        "Starting & Ending Depot",
        options=depot_options,
        index=0,
        key="route_depot_loc",
        help="The collection vehicle departs from and returns to this designated depot."
    )

with col_cfg3:
    waste_threshold = st.slider(
        "Minimum Waste Filter (kg)",
        min_value=0.0,
        max_value=25.0,
        value=0.0,
        step=1.0,
        key="route_waste_threshold",
        help="Only include locations whose predicted or historical daily average waste meets this threshold (depot is always kept)."
    )

effective_locs = []
for loc in selected_locs:
    ref_w = float(predictions[loc]) if loc in predictions else float(hist_means.get(loc, 0.0))
    if loc == selected_depot or ref_w >= waste_threshold:
        effective_locs.append(loc)

if selected_depot in effective_locs:
    effective_locs = [selected_depot] + [l for l in effective_locs if l != selected_depot]

if len(effective_locs) < 2:
    st.warning("⚠️ Please select at least 2 locations that meet the waste filter to compute a collection tour.")
    st.stop()

# ── Priority Inspection Table ─────────────────────────────────────────────────
prio_rows = []
for loc in effective_locs:
    is_ml_pred = loc in predictions
    w = float(predictions[loc]) if is_ml_pred else float(hist_means.get(loc, 0.0))
    if w >= high_thresh:
        prio_badge = "🔴 High Priority"
    elif w >= med_thresh:
        prio_badge = "🟡 Medium Priority"
    else:
        prio_badge = "🟢 Normal Priority"
    prio_rows.append({
        "Collection Location": f"{loc} (Depot)" if loc == selected_depot else loc,
        "Waste Basis (kg)": round(w, 2),
        "Value Source": "ML Forecast" if is_ml_pred else "Historical Avg",
        "Collection Urgency": prio_badge,
    })

prio_df = pd.DataFrame(prio_rows).sort_values("Waste Basis (kg)", ascending=False)
with st.expander("📊 Hub Forecasts & Collection Priority Table", expanded=False):
    st.dataframe(prio_df, width="stretch", hide_index=True)

# ── Optimization Trigger & Dynamic Recalculation ───────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)

locs_valid = [l for l in effective_locs if l in coords_dict]
coords_tuple = tuple(
    (round(float(coords_dict[l][0]), 6), round(float(coords_dict[l][1]), 6))
    for l in locs_valid
)

current_route_signature = (
    selected_depot,
    tuple(locs_valid),
    coords_tuple,
    tuple((loc, round(float(predictions.get(loc, hist_means.get(loc, 0.0))), 2)) for loc in locs_valid),
    fs_strategy,
    ls_meta,
    solver_time_limit,
)
last_signature = st.session_state.get("_last_route_signature")
has_existing_route = "route_results" in st.session_state and bool(st.session_state["route_results"])
inputs_changed = has_existing_route and (last_signature != current_route_signature)

col_btn1, col_btn2 = st.columns([1.6, 3])
with col_btn1:
    run_opt = st.button("🚀 Run Route Optimization", type="primary", width="stretch")
with col_btn2:
    st.caption(
        f"⚙️ Solver config (from Settings): `{fs_strategy}` + `{ls_meta}` · "
        f"Time limit: `{solver_time_limit}s` · OR-Tools: `{'v' + ORTOOLS_VERSION if ORTOOLS_AVAILABLE else 'Not Installed'}`"
    )

if run_opt or inputs_changed or has_existing_route:
    if run_opt or inputs_changed:
        try:
            if len(locs_valid) < 2:
                st.error("Insufficient locations with valid coordinates.")
                st.stop()

            results = solve_route_cached(
                tuple(locs_valid),
                coords_tuple,
                selected_depot,
                first_solution_strategy=fs_strategy,
                local_search_metaheuristic=ls_meta,
                time_limit_seconds=solver_time_limit,
            )

            st.session_state["route_results"] = results
            st.session_state["_last_route_signature"] = current_route_signature

            solver_type = results.get("solver_type", "fallback")
            solver_engine = results.get("solver_used", "")
            if run_opt:
                if solver_type == "ortools":
                    st.success(f"✅ Route optimized using {solver_engine}.")
                elif solver_type == "direct_roundtrip":
                    st.info(f"ℹ️ Two locations selected: {solver_engine} computed.")
                else:
                    st.warning(f"⚠️ Fallback heuristic used: {solver_engine}.")
            elif inputs_changed:
                st.info("🔄 Route automatically recalculated to match your updated locations, coordinates, or predictions.")
        except Exception as exc:
            st.error(f"Routing algorithm error: {exc}")
            st.stop()

    results = st.session_state.get("route_results", {})
    if not results:
        st.stop()

    # ── Performance Metric Cards ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🏆 Route Optimization Results")

    solver_used = results.get("solver_used", "Unknown Solver")
    solver_type = results.get("solver_type", "fallback")

    if solver_type == "ortools":
        badge_style = "background:#16866A; color:#FFFFFF;"
        badge_text = "Google OR-Tools Solver Active"
        box_style = "background:rgba(22,134,106,0.08); border-left:4px solid #16866A;"
        opt_card_title = "Optimized OR-Tools Tour"
        opt_card_sub = "Solved via Google OR-Tools TSP"
    elif solver_type == "direct_roundtrip":
        badge_style = "background:#5285E0; color:#FFFFFF;"
        badge_text = "Direct Two-Location Round Trip"
        box_style = "background:rgba(82,133,224,0.10); border-left:4px solid #5285E0;"
        opt_card_title = "Direct Round Trip"
        opt_card_sub = "Exact 2-stop closed tour"
    else:
        badge_style = "background:#E09332; color:#FFFFFF;"
        badge_text = "Fallback Heuristic Active"
        box_style = "background:rgba(224,147,50,0.12); border-left:4px solid #E09332;"
        opt_card_title = "Fallback Heuristic Tour"
        opt_card_sub = "Nearest-neighbour heuristic (not OR-Tools)"

    st.markdown(f"""
    <div style="{box_style} border-radius:8px; padding:0.65rem 1rem; margin-bottom:1rem; font-size:0.85rem; color:#123D32; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
        <span>⚙️ <strong>Active Solver:</strong> {solver_used} &nbsp;|&nbsp; <strong>Depot:</strong> {results.get('depot', selected_depot)}</span>
        <span style="{badge_style} border-radius:999px; padding:0.2rem 0.65rem; font-size:0.75rem; font-weight:700;">{badge_text}</span>
    </div>
    """, unsafe_allow_html=True)

    est_fuel_saved = max(0.0, results["distance_saved_km"] * fuel_cost_per_km)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #888;">
            <div class="metric-label">Original Sequential Tour</div>
            <div class="metric-value">{results['original_distance_km']:.3f} km</div>
            <div class="metric-delta">Unoptimized sequential order</div>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #16866A;">
            <div class="metric-label">{opt_card_title}</div>
            <div class="metric-value">{results['optimized_distance_km']:.3f} km</div>
            <div class="metric-delta">{opt_card_sub}</div>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #C5A66A;">
            <div class="metric-label">Estimated Distance Saved</div>
            <div class="metric-value" style="color:#16866A;">{results['distance_saved_km']:.3f} km</div>
            <div class="metric-delta">Est. fuel cost delta: ₹{est_fuel_saved:.2f}/trip</div>
        </div>
        """, unsafe_allow_html=True)

    with k4:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #123D32;">
            <div class="metric-label">Estimated Reduction</div>
            <div class="metric-value" style="color:#123D32;">{results['percentage_reduction']:.1f}%</div>
            <div class="metric-delta">Straight-line Haversine basis</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Original vs Optimized Route Sequences ─────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    orig_route = results.get("original_route", [])
    opt_route = results.get("optimized_route", [])

    st.markdown("### 📋 Original vs. Optimized Visiting Sequences")
    st.markdown(
        f"**Original Sequential Route ({results['original_distance_km']:.3f} km):** "
        + " ➔ ".join(orig_route)
    )
    st.markdown(f"**Optimized Route ({results['optimized_distance_km']:.3f} km):**")

    route_html = '<div style="display:flex; flex-wrap:wrap; align-items:center; gap:0.6rem; margin:0.8rem 0 1rem;">'
    for i, stop in enumerate(opt_route):
        is_depot_end = (i == 0 or i == len(opt_route) - 1)
        stop_label = f"{stop} (Depot)" if is_depot_end else stop
        border_col = "#123D32" if is_depot_end else "#16866A"
        route_html += f"""
        <div style="background:#FFFFFF; border:1px solid {border_col}; border-radius:8px; padding:0.45rem 0.85rem; display:flex; align-items:center; gap:0.5rem; box-shadow:0 1px 4px rgba(0,0,0,0.06);">
            <span style="background:{border_col}; color:#FFFFFF; border-radius:50%; width:1.5rem; height:1.5rem; display:flex; align-items:center; justify-content:center; font-size:0.75rem; font-weight:700;">{i+1}</span>
            <span style="font-weight:600; color:#123D32; font-size:0.88rem;">{stop_label}</span>
        </div>
        """
        if i < len(opt_route) - 1:
            route_html += '<span style="color:#C5A66A; font-weight:800; font-size:1.1rem;">➔</span>'
    route_html += '</div>'
    st.markdown(route_html, unsafe_allow_html=True)

    # ── Interactive Route Tour Map (Cached) ───────────────────────────────────
    st.markdown("---")
    st.markdown("### 🗺️ Interactive Smart Campus Route Tour Map")
    st.markdown(
        "Interactive OpenStreetMap rendering the collection tour across **simulated demonstration campus coordinates** "
        "(until field-verified GPS coordinates are supplied):"
    )

    map_locs_data = []
    for loc in locs_valid:
        c = coords_dict[loc]
        avg_w = float(hist_means.get(loc, 0.0))
        pred_w = float(predictions[loc]) if loc in predictions else None
        ref_w = pred_w if pred_w is not None else avg_w
        prio = "High" if ref_w >= high_thresh else ("Medium" if ref_w >= med_thresh else "Normal")
        map_locs_data.append({
            "name": loc,
            "lat": c[0],
            "lon": c[1],
            "avg_waste": avg_w,
            "pred_waste": pred_w,
            "priority": prio,
        })

    if map_locs_data:
        route_map_fig = build_campus_map(map_locs_data, route_order=opt_route, height=480)
        st.plotly_chart(route_map_fig, width="stretch", config={"displaylogo": False})

    # ── Engineering Methodology & Scope Note ──────────────────────────────────
    st.markdown("""
    <div style="background:#FFFFFF; border-radius:10px; padding:1.1rem 1.3rem; border-left:4px solid #C5A66A; box-shadow:0 1px 4px rgba(0,0,0,0.06); margin-top:1rem;">
        <h4 style="margin-top:0; color:#123D32; font-size:0.95rem;">🔬 Distance Methodology, Simulated Coordinates & Scope Disclosure</h4>
        <p style="font-size:0.86rem; color:#444; line-height:1.6; margin-bottom:0.45rem;">
            <strong>Simulated Demonstration Coordinates:</strong> Campus latitudes and longitudes are simulated demonstration coordinates until actual field-verified GPS coordinates are supplied.
        </p>
        <p style="font-size:0.86rem; color:#444; line-height:1.6; margin-bottom:0.45rem;">
            <strong>Haversine Straight-Line Estimates (Not Road Distances):</strong> Distances and percentage savings are calculated using the straight-line <strong>Haversine great-circle formula</strong>. Actual road travel distances depend on street geometry, one-way lanes, and pedestrian restrictions and would require a road-network matrix (e.g., OSRM or Google Maps Distance Matrix API).
        </p>
        <p style="font-size:0.86rem; color:#444; line-height:1.6; margin-bottom:0;">
            <strong>Vehicle Capacity Scope (Future Enhancement):</strong> This implementation solves the single-vehicle Traveling Salesperson Problem (TSP) where every selected location is visited once from and back to the depot. Vehicle payload capacity constraints (Capacitated VRP / CVRP) are not enforced in the current solver and are planned as a future enhancement.
        </p>
    </div>
    """, unsafe_allow_html=True)
else:
    st.info("👉 Select your collection locations and depot above, then click **🚀 Run Route Optimization** to compute the optimal tour.")
