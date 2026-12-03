"""
app.py — EcoFlow AI main entry point
"""

import streamlit as st
import runpy
import os

st.set_page_config(
    page_title="Overview Dashboard · EcoFlow AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    st.switch_page("pages/01_Overview_Dashboard.py")
except Exception:
    dashboard_path = os.path.join(os.path.dirname(__file__), "pages", "01_Overview_Dashboard.py")
    runpy.run_path(dashboard_path)
