"""
pages/03_Location_Management.py
EcoFlow AI — Location Management Module (cached location telemetry & map)
"""

import streamlit as st
import pandas as pd
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.ui_helper import init_page, render_header, get_settings, get_dataset_key, invalidate_derived_state
from modules.analytics import get_normalized_dataset, get_location_stats, build_campus_map
from config.settings import LOCATIONS, LOCATION_COORDS


@st.cache_data(show_spinner=False, max_entries=16)
def _get_location_summary_cached(_norm_df: pd.DataFrame, dataset_key: str):
    _ = dataset_key
    if _norm_df.empty:
        return pd.DataFrame(columns=["location", "mean", "sum", "max", "min", "count"]), {}
    loc_stats = get_location_stats(_norm_df)
    last_dates = _norm_df.groupby("location")["date"].max().dt.strftime("%Y-%m-%d").to_dict()
    return loc_stats, last_dates


init_page("Location Management", "📍")

render_header(
    "Location Management",
    "Manage campus collection points, priority classifications, and coordinates used by route optimization."
)

st.markdown("""
<div style="background:rgba(22,134,106,0.08); border-left:4px solid #16866A; border-radius:8px; padding:0.7rem 1.1rem; margin-bottom:1.2rem; font-size:0.87rem; color:#123D32;">
    📍 <strong>Simulated Demonstration Coordinates:</strong> Default latitude/longitude coordinates are simulated demonstration coordinates for prototyping until actual field-verified campus GPS coordinates are entered below.
</div>
""", unsafe_allow_html=True)

df = st.session_state.get("dataset")
if df is None or df.empty:
    st.warning("⚠️ No dataset loaded. Please navigate to **Dataset Management** to load data.")
    st.stop()

settings = get_settings()
high_thresh = float(settings["high_priority_threshold_kg"])
med_thresh = float(settings["medium_priority_threshold_kg"])

current_locations = st.session_state.get("locations", LOCATIONS.copy())
coords_dict = st.session_state.get("location_coords", LOCATION_COORDS.copy())

dataset_key = get_dataset_key(df)
norm_df = get_normalized_dataset(df, dataset_key)
loc_stats, last_dates = _get_location_summary_cached(norm_df, dataset_key)
stats_by_loc = loc_stats.set_index("location").to_dict("index") if not loc_stats.empty else {}

# ── Summary KPI Strip ─────────────────────────────────────────────────────────
top_loc_stat = loc_stats.sort_values("mean", ascending=False).iloc[0] if not loc_stats.empty else None
col_k1, col_k2, col_k3, col_k4 = st.columns(4)
with col_k1:
    st.metric("Active Hubs", len(current_locations))
with col_k2:
    high_count = int((loc_stats["mean"] >= high_thresh).sum()) if not loc_stats.empty else 0
    st.metric("High-Priority Hubs", high_count)
with col_k3:
    st.metric("Top Waste Point", top_loc_stat["location"] if top_loc_stat is not None else "N/A")
with col_k4:
    max_avg = float(top_loc_stat["mean"]) if top_loc_stat is not None else 0.0
    st.metric("Peak Daily Average", f"{max_avg:.1f} kg/day")

st.markdown("---")

# ── Search, Filter & Directory Table (Fragment avoids re-rendering the map on search) ──
predictions = st.session_state.get("predictions", {}) or {}

all_hub_records = []
map_locations_data = []
for loc in current_locations:
    row_info = stats_by_loc.get(loc)
    has_records = row_info is not None
    mean_val = float(row_info["mean"]) if has_records else 0.0
    peak_val = float(row_info["max"]) if has_records else 0.0
    pred_val = float(predictions[loc]) if loc in predictions else None
    ref_val = pred_val if pred_val is not None else mean_val

    if ref_val >= high_thresh:
        prio_label = "High"
    elif ref_val >= med_thresh:
        prio_label = "Medium"
    else:
        prio_label = "Normal"

    coord = coords_dict.get(loc, (12.9715, 77.5945))
    map_locations_data.append({
        "name": loc,
        "lat": coord[0],
        "lon": coord[1],
        "avg_waste": mean_val,
        "pred_waste": pred_val,
        "priority": prio_label,
    })
    all_hub_records.append({
        "Location Name": loc,
        "Priority": prio_label,
        "Historical Daily Avg (kg)": round(mean_val, 2) if has_records else None,
        "ML Forecast (kg)": round(pred_val, 2) if pred_val is not None else None,
        "Peak Recorded (kg)": round(peak_val, 2) if has_records else None,
        "Latitude": coord[0],
        "Longitude": coord[1],
        "Latest Record Date": last_dates.get(loc, "No records yet"),
    })


@st.fragment
def _render_directory_fragment():
    col_search, col_filter, col_add_btn = st.columns([2, 1.5, 1])
    with col_search:
        search_query = st.text_input("🔍 Search Locations", placeholder="Type location name (e.g. Canteen, Hostel)...")
    with col_filter:
        filter_priority = st.selectbox("Filter by Priority", ["All Priorities", "High Priority", "Medium Priority", "Normal Priority"])
    with col_add_btn:
        st.write("")
        st.write("")
        toggle_add = st.button("➕ Add Location", width="stretch")

    if toggle_add:
        st.session_state["_show_add_form"] = not st.session_state.get("_show_add_form", False)

    if st.session_state.get("_show_add_form", False):
        with st.container(border=True):
            st.markdown("#### Add New Collection Location")
            with st.form("add_loc_form"):
                a_col1, a_col2, a_col3 = st.columns(3)
                with a_col1:
                    new_loc_name = st.text_input("Location Name", placeholder="e.g. Innovation Center")
                with a_col2:
                    new_lat = st.number_input("Latitude", value=12.9715, format="%.5f")
                with a_col3:
                    new_lon = st.number_input("Longitude", value=77.5945, format="%.5f")

                submit_add = st.form_submit_button("Save Location", type="primary")
                if submit_add:
                    clean_name = new_loc_name.strip()
                    if clean_name and clean_name not in current_locations:
                        current_locations.append(clean_name)
                        coords_dict[clean_name] = (float(new_lat), float(new_lon))
                        st.session_state["locations"] = current_locations
                        st.session_state["location_coords"] = coords_dict
                        st.session_state["_show_add_form"] = False
                        invalidate_derived_state(clear_models=False, clear_routes=True, clear_reports=True)
                        st.success(f"✅ Added '{clean_name}' to active collection points!")
                        st.rerun()
                    elif clean_name in current_locations:
                        st.error("A location with this name already exists.")
                    else:
                        st.error("Please provide a valid location name.")

    filtered_rows = []
    q_low = search_query.lower() if search_query else ""
    for rec in all_hub_records:
        if q_low and q_low not in rec["Location Name"].lower():
            continue
        if filter_priority == "High Priority" and rec["Priority"] != "High":
            continue
        if filter_priority == "Medium Priority" and rec["Priority"] != "Medium":
            continue
        if filter_priority == "Normal Priority" and rec["Priority"] != "Normal":
            continue
        filtered_rows.append(rec)

    st.markdown("### 📋 Collection Locations Directory")
    if filtered_rows:
        st.dataframe(pd.DataFrame(filtered_rows), width="stretch", hide_index=True)
    else:
        st.info("No locations match the current search or filter criteria.")


_render_directory_fragment()

# ── Interactive Smart Campus Map ──────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🗺️ Interactive Smart Campus Waste Map (Simulated Demo Coordinates)")
st.markdown(
    f"Priority thresholds: "
    f"<span style='color:#E05252; font-weight:700;'>🔴 High (&ge;{high_thresh:.1f} kg)</span> &nbsp;|&nbsp; "
    f"<span style='color:#E09332; font-weight:700;'>🟡 Medium ({med_thresh:.1f}–{high_thresh:.1f} kg)</span> &nbsp;|&nbsp; "
    f"<span style='color:#16866A; font-weight:700;'>🟢 Normal (&lt;{med_thresh:.1f} kg)</span>.",
    unsafe_allow_html=True
)

if map_locations_data:
    campus_map_fig = build_campus_map(map_locations_data, route_order=None, height=440)
    st.plotly_chart(campus_map_fig, width="stretch", config={"displaylogo": False})

# ── Edit & Delete Location Panel ──────────────────────────────────────────────
st.markdown("---")
with st.expander("✏️ Edit Coordinates or Remove Locations", expanded=False):
    ed_col1, ed_col2 = st.columns(2)
    with ed_col1:
        st.markdown("**Update Location Coordinates**")
        loc_to_edit = st.selectbox("Select Location to Edit", current_locations, key="sel_edit_loc")
        cur_coord = coords_dict.get(loc_to_edit, (12.9715, 77.5945))
        if st.session_state.get("_prev_edit_loc") != loc_to_edit or "edit_lat_in" not in st.session_state:
            st.session_state["edit_lat_in"] = float(cur_coord[0])
            st.session_state["edit_lon_in"] = float(cur_coord[1])
            st.session_state["_prev_edit_loc"] = loc_to_edit

        edit_lat = st.number_input("New Latitude", format="%.5f", key="edit_lat_in")
        edit_lon = st.number_input("New Longitude", format="%.5f", key="edit_lon_in")
        if st.button("Save Coordinate Updates", type="primary"):
            coords_dict[loc_to_edit] = (float(edit_lat), float(edit_lon))
            st.session_state["location_coords"] = coords_dict
            invalidate_derived_state(clear_models=False, clear_routes=True, clear_reports=True)
            st.success(f"✅ Coordinates updated for {loc_to_edit}! Route Optimizer will recalculate.")
            st.rerun()

    with ed_col2:
        st.markdown("**Remove Location**")
        loc_to_del = st.selectbox("Select Location to Remove", current_locations, key="sel_del_loc")
        st.caption("Removing a location takes it off active route optimization itineraries.")
        if st.button("🗑️ Delete Location", type="secondary"):
            if len(current_locations) > 2:
                current_locations.remove(loc_to_del)
                coords_dict.pop(loc_to_del, None)
                st.session_state["locations"] = current_locations
                st.session_state["location_coords"] = coords_dict
                invalidate_derived_state(clear_models=False, clear_routes=True, clear_reports=True)
                st.success(f"Removed {loc_to_del} from active hubs.")
                st.rerun()
            else:
                st.error("At least 2 active collection points must remain.")
