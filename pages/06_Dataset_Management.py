"""
pages/06_Dataset_Management.py
EcoFlow AI — Dataset Management Module (lazy segmented sections & atomic invalidation)
"""

import streamlit as st
import pandas as pd
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.ui_helper import (
    init_page,
    render_header,
    get_dataset_key,
    set_active_dataset,
)
from modules.data_loader import (
    load_sample_data,
    load_uploaded_data,
    validate_dataset,
    get_dataset_info,
)
from modules.preprocessor import clean_data, feature_engineer

init_page("Dataset Management", "🗂️")

render_header(
    "Dataset Management",
    "Upload custom CSV/Excel telemetry, inspect data quality diagnostics, clean records, or restore the bundled synthetic demo dataset."
)

st.markdown("""
<div style="background:rgba(22,134,106,0.08); border-left:4px solid #16866A; border-radius:8px; padding:0.7rem 1.1rem; margin-bottom:1.2rem; font-size:0.87rem; color:#123D32;">
    🌿 <strong>Synthetic Demo Data Notice:</strong> The bundled dataset (<code>data/sample_dataset.csv</code>) is <strong>synthetic demonstration data</strong> generated for academic evaluation. Uploading your own CSV or Excel file automatically updates the Dashboard, Analytics, and invalidates cached ML models so they retrain on your uploaded data.
</div>
""", unsafe_allow_html=True)

# ── Lazy Section Navigation (avoids computing diagnostics/cleaning/templates until selected) ──
DM_SECTIONS = [
    "📂 Data Sources & Upload",
    "👁️ Dataset Preview & Quality",
    "🧹 Clean & Preprocess Data",
    "📋 Download CSV Template",
]
active_dm_section = st.segmented_control(
    "Dataset Section",
    options=DM_SECTIONS,
    default=DM_SECTIONS[0],
    selection_mode="single",
    required=True,
    key="dataset_section_nav",
    label_visibility="collapsed",
    width="stretch",
) or DM_SECTIONS[0]

st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

# ── Section 1: Data Sources & Upload ──────────────────────────────────────────
if active_dm_section == DM_SECTIONS[0]:
    st.markdown("### Active Data Source")
    col_u1, col_u2 = st.columns(2)

    with col_u1:
        with st.container(border=True):
            st.markdown("#### 🌿 Bundled Synthetic Demo Dataset")
            st.markdown(
                "Restore the pre-configured 183-day **synthetic demonstration dataset** "
                "(1,464 records across 8 campus locations)."
            )
            if st.button("Restore Bundled Synthetic Demo Dataset", type="primary", width="stretch"):
                try:
                    sample_df = load_sample_data()
                    st.session_state.pop("_last_uploaded_file", None)
                    set_active_dataset(sample_df, is_custom=False)
                    st.success(f"✅ Restored bundled synthetic demo dataset ({len(sample_df):,} records). Models will retrain automatically.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to load sample dataset: {exc}")

    with col_u2:
        with st.container(border=True):
            st.markdown("#### 📁 Upload Custom CSV / Excel")
            st.markdown(
                "Upload your own collection records (`.csv`, `.xlsx`, `.xls`). "
                "Required columns: `date`, `location`, `waste_quantity_kg`."
            )
            uploaded = st.file_uploader(
                "Upload CSV or Excel File",
                type=["csv", "xlsx", "xls"],
                key="dataset_file_uploader",
                label_visibility="collapsed",
            )
            if uploaded is not None:
                upload_sig = (uploaded.name, uploaded.size)
                if st.session_state.get("_last_uploaded_file") != upload_sig:
                    try:
                        up_df = load_uploaded_data(uploaded)
                        is_valid, issues = validate_dataset(up_df)
                        if is_valid:
                            st.session_state["_last_uploaded_file"] = upload_sig
                            set_active_dataset(up_df, is_custom=True)
                            st.success(f"✅ Uploaded '{uploaded.name}' ({len(up_df):,} rows). Cached models cleared for retraining.")
                            st.rerun()
                        else:
                            st.error("❌ Dataset validation failed:")
                            for issue in issues:
                                st.markdown(f"- ❌ {issue}")
                    except Exception as exc:
                        st.error(f"❌ File reading error: {exc}")
                else:
                    st.success(f"✅ Active uploaded file: **{uploaded.name}**")

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🗑️ Clear Active Dataset", type="secondary"):
        st.session_state.pop("_last_uploaded_file", None)
        set_active_dataset(None, is_custom=False)
        st.success("Active dataset and cached model/route states cleared.")
        st.rerun()

# ── Section 2: Dataset Preview & Quality (Computed ONLY when selected) ────────
elif active_dm_section == DM_SECTIONS[1]:
    df = st.session_state.get("dataset")
    if df is None or df.empty:
        st.info("No active dataset loaded. Please restore the bundled synthetic demo dataset or upload a file in **Data Sources & Upload**.")
    else:
        dkey = get_dataset_key(df)
        info = get_dataset_info(df, dataset_key=dkey)
        st.markdown(f"### Dataset Overview: {info['n_rows']:,} Rows × {len(df.columns)} Columns")

        q1, q2, q3, q4, q5 = st.columns(5)
        with q1:
            st.metric("Total Records", f"{info['n_rows']:,}")
        with q2:
            st.metric("Unique Locations", info["n_locations"])
        with q3:
            st.metric("Missing Cells", f"{info['total_missing']:,}")
        with q4:
            st.metric("Duplicate (Date+Loc)", f"{info['date_location_duplicates']:,}")
        with q5:
            st.metric("Invalid Dates / Neg", f"{info['invalid_dates']} / {info['negative_waste_count']}")

        st.markdown("#### Filtered Data Browser")
        f_c1, f_c2 = st.columns(2)
        with f_c1:
            locs_filter = ["All Locations"] + info["locations_list"]
            prev_loc = st.selectbox("Filter View by Location", locs_filter, key="prev_loc_f")
        with f_c2:
            num_rows = st.slider("Rows to Display", 10, 200, 25, 25)

        if prev_loc != "All Locations" and "location" in df.columns:
            df_display = df[df["location"].astype(str).str.strip() == prev_loc]
        else:
            df_display = df

        st.dataframe(df_display.head(num_rows), width="stretch", hide_index=True)

        st.markdown("#### Column Quality Diagnostics")
        col_diags = []
        n_rows_safe = max(1, len(df))
        for col in df.columns:
            miss = int(info["missing_counts"].get(col, 0))
            col_diags.append({
                "Column Header": col,
                "Data Type": str(df[col].dtype),
                "Missing Values": miss,
                "Missing %": f"{(miss / n_rows_safe * 100):.1f}%",
                "Unique Values": int(df[col].nunique()),
            })
        st.dataframe(pd.DataFrame(col_diags), width="stretch", hide_index=True)

# ── Section 3: Clean & Preprocess Data (Computed ONLY when selected) ──────────
elif active_dm_section == DM_SECTIONS[2]:
    df = st.session_state.get("dataset")
    if df is None or df.empty:
        st.info("No active dataset loaded.")
    else:
        st.markdown("### Automated Data Cleansing & Feature Engineering")
        st.markdown(
            "Removes invalid dates and blank locations, merges duplicate `(date, location)` records, "
            "replaces negative/missing waste values with per-location medians, removes statistical `3×IQR` outliers, "
            "and computes calendar and temporal lag features."
        )

        c_act1, c_act2 = st.columns(2)
        with c_act1:
            run_clean_btn = st.button("🧹 Run Data Cleansing Pipeline", type="primary", width="stretch")
        with c_act2:
            apply_clean_btn = st.button(
                "✅ Apply Cleansed Data as Active Dataset",
                type="secondary",
                width="stretch",
                disabled=("_cleaned_base_df" not in st.session_state),
                help="Replaces the active dataset with the cleansed data and invalidates old models for retraining."
            )

        if run_clean_btn:
            with st.spinner("Cleansing records and computing temporal features..."):
                try:
                    df_clean = clean_data(df)
                    df_engineered = feature_engineer(df_clean)
                    st.session_state["_cleaned_base_df"] = df_clean
                    st.session_state["_cleaned_df"] = df_engineered
                    st.success(
                        f"✅ Cleansing complete! {len(df):,} raw rows → {len(df_clean):,} clean deduplicated rows "
                        f"with {len(df_engineered.columns)} engineered columns."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Cleansing failed: {exc}")

        if apply_clean_btn and "_cleaned_base_df" in st.session_state:
            cleaned_base = st.session_state["_cleaned_base_df"].copy()
            cleaned_base["date"] = pd.to_datetime(cleaned_base["date"]).dt.strftime("%Y-%m-%d")
            set_active_dataset(cleaned_base, is_custom=st.session_state.get("is_custom_dataset", False))
            st.success("✅ Cleansed dataset is now active across the application! Cached models invalidated.")
            st.rerun()

        if "_cleaned_df" in st.session_state:
            cleaned_preview = st.session_state["_cleaned_df"]
            st.markdown("#### Cleansed & Feature-Engineered Dataset Preview")
            st.dataframe(cleaned_preview.head(25), width="stretch", hide_index=True)

            csv_buf = io.StringIO()
            cleaned_preview.to_csv(csv_buf, index=False)
            st.download_button(
                label="⬇️ Download Processed Dataset (CSV)",
                data=csv_buf.getvalue(),
                file_name="ecoflow_cleansed_dataset.csv",
                mime="text/csv",
                type="primary",
            )

# ── Section 4: Download CSV Template (Generated ONLY when selected) ───────────
elif active_dm_section == DM_SECTIONS[3]:
    st.markdown("### 📋 Downloadable Sample CSV Template")
    st.markdown(
        "Use this standard template to format your own campus waste records before importing into EcoFlow AI."
    )

    template_data = {
        "date": ["2024-06-01", "2024-06-01", "2024-06-01", "2024-06-02", "2024-06-02"],
        "location": ["College Canteen", "Main Academic Block", "Library", "College Canteen", "Library"],
        "waste_quantity_kg": [24.5, 12.0, 4.8, 22.3, 5.1],
        "day_of_week": ["Saturday", "Saturday", "Saturday", "Sunday", "Sunday"],
        "month": [6, 6, 6, 6, 6],
        "is_weekend": [1, 1, 1, 1, 1],
        "temperature_celsius": [28.5, 28.5, 28.5, 29.0, 29.0],
        "rainfall_mm": [0.0, 0.0, 0.0, 1.2, 1.2],
    }
    template_df = pd.DataFrame(template_data)
    st.dataframe(template_df, width="stretch", hide_index=True)

    st.download_button(
        label="⬇️ Download Sample Template CSV",
        data=template_df.to_csv(index=False),
        file_name="ecoflow_sample_template.csv",
        mime="text/csv",
        type="primary",
    )
