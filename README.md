🚀 **[CLICK HERE TO VIEW THE LIVE WEBSITE](https://ecoflow-ai-tabinda.streamlit.app/)**

🌐 **Live Demo:** https://ecoflow-ai-tabinda.streamlit.app/

---


# EcoFlow AI — AI-Based Waste Generation Prediction and Smart Collection Optimizer

> **Engineering Mini-Project**  
> *Bachelor of Engineering in Artificial Intelligence & Machine Learning / Computer Science*

---

## 🌿 Project Overview

**EcoFlow AI** is an interactive Python/Streamlit web application for institutional campus waste forecasting and collection route planning. It combines **Scikit-learn regression models** (Linear Regression and Random Forest Regressor evaluated with leakage-free recursive multi-day temporal validation) with **Google OR-Tools TSP optimization** and exportable **CSV & ReportLab PDF reports**.

---

## 🏛️ Project Architecture

```text
Smart-Waste-Optimizer/
├── app.py                             # Streamlit entry point (redirects to Overview Dashboard)
├── requirements.txt                   # Verified Python dependencies
├── tests_system.py                    # 9-stage automated functional & Streamlit AppTest suite
├── README.md                          # Installation, testing, and demonstration guide
│
├── .streamlit/
│   └── config.toml                    # Forest-green & ivory theme configuration
│
├── assets/
│   └── styles.css                     # Custom cards, badges, tables, and sidebar styling
│
├── config/
│   └── settings.py                    # Default locations, simulated demo coordinates, palette
│
├── data/
│   ├── sample_dataset.csv             # Bundled synthetic demo dataset (1,464 rows, 183 days, 8 locations)
│   └── generate_dataset.py            # Synthetic dataset generator
│
├── modules/
│   ├── data_loader.py                 # CSV/Excel ingestion, validation, duplicate & quality diagnostics
│   ├── preprocessor.py                # Leakage-free temporal split, train-only medians/IQR/LabelEncoder
│   ├── ml_models.py                   # Linear Regression, Random Forest, recursive multi-day & walk-forward eval
│   ├── route_optimizer.py             # Haversine matrix, Google OR-Tools TSP, direct round trip & fallback
│   ├── analytics.py                   # Daily/weekly/monthly stats, OpenStreetMap builder, dynamic insights
│   ├── report_generator.py            # Structured CSV and ReportLab PDF report compilers
│   └── ui_helper.py                   # Shared session state, active settings store, and sidebar UI
│
└── pages/
    ├── 01_Overview_Dashboard.py       # KPIs, waste trends, interactive campus map, dynamic insights
    ├── 02_Waste_Prediction.py         # Interactive inputs, recursive forecasting, dual-model results
    ├── 03_Location_Management.py      # Location directory, search/filter, add/edit/delete hubs
    ├── 04_Smart_Route_Optimizer.py    # Depot selector, OR-Tools TSP optimization, tour comparison & map
    ├── 05_Analytics_&_Reports.py      # Time-series & location analytics, CSV/PDF report exports
    ├── 06_Dataset_Management.py       # CSV/Excel upload, validation, cleansing pipeline, template export
    ├── 07_Model_Performance.py        # Recursive & 1-step metrics, scatter, residuals, feature importance
    └── 08_Settings.py                 # Active ML, OR-Tools, and priority threshold configuration
```

---

## 💻 Verified Environment & Technology Stack

Verified on Windows with **Python 3.12.1**:

| Component | Package / Version |
|---|---|
| Web UI | `streamlit` (`1.67.0`) |
| Data Processing | `pandas` (`3.0.3`), `numpy` (`2.4.4`), `openpyxl` (`3.1.5`) |
| Machine Learning | `scikit-learn` (`1.8.0`) — Linear Regression & Random Forest Regressor |
| Route Optimization | `ortools` (`9.15.6755`) — Google OR-Tools TSP (`pywrapcp`) |
| Visualization | `plotly` (`7.1.0`) — Interactive charts & OpenStreetMap (`Scattermap`) |
| PDF Reports | `reportlab` (`5.1.0`), `Pillow` (`13.0.0`) |

---

## ⚡ Windows Installation & Execution Instructions

### 1. Open PowerShell in the Project Folder
```powershell
cd "c:\Users\dtabi\OneDrive\Desktop\Smart-Waste-Optimizer"
```

### 2. Create and Activate a Virtual Environment (Recommended)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install All Dependencies
```powershell
pip install -r requirements.txt
```

Verify Google OR-Tools specifically:
```powershell
python -c "import ortools; print('Google OR-Tools:', ortools.__version__)"
```

### 4. Run the Complete Automated System & UI Test Suite
```powershell
python tests_system.py
```
This runs 9 automated verification stages: syntax compilation, dependency imports, CSV/Excel uploads & validation, adversarial data-leakage probes, recursive multi-day ML evaluation & metric math checks, user-input prediction responsiveness, Google OR-Tools TSP verification for $N=2,3,4,5,8$ (failing strictly if fallback is used for $N\ge3$), CSV/PDF report compilation, and headless Streamlit `AppTest` execution of all 8 pages.

### 5. Launch the Web Application on Windows
```powershell
streamlit run app.py
```
Then open your browser to: **http://localhost:8501**

---

## 🎓 Module-by-Module Demonstration Walkthrough

1. **Overview Dashboard (`01_Overview_Dashboard.py`):** Show KPIs, 7-day moving average trend, waste distribution donut chart, simulated campus map, and data-driven insights.
2. **Waste Prediction (`02_Waste_Prediction.py`):** Select a location, future date, waste category, and recent baseline kg, then click **🔮 Predict Waste Quantity**. Both Linear Regression and Random Forest predictions update immediately and share the recommended model's forecast with the Dashboard and Route Optimizer.
3. **Location Management (`03_Location_Management.py`):** Search/filter collection hubs, add a new location, or edit coordinates (updating coordinates automatically invalidates stale routes).
4. **Smart Route Optimizer (`04_Smart_Route_Optimizer.py`):** Pick locations and starting depot, then click **🚀 Run Route Optimization**. Confirm the active solver banner (`Google OR-Tools Solver Active` for 3+ locations, or `Direct Two-Location Round Trip` for 2 locations), compare Original vs. Optimized tour sequences and distances, and view the mapped tour.
5. **Analytics & Reports (`05_Analytics_&_Reports.py`):** Switch Daily/Weekly/Monthly views, inspect location trends and model/route benchmarks, and download CSV and PDF reports.
6. **Dataset Management (`06_Dataset_Management.py`):** Upload a custom CSV or Excel (`.xlsx`) file with columns `date`, `location`, `waste_quantity_kg`, inspect duplicate/missing/invalid diagnostics, run and apply the cleansing pipeline, or restore the bundled synthetic demo dataset.
7. **Model Performance (`07_Model_Performance.py`):** Present the leakage-free recursive multi-day evaluation metrics (MAE, RMSE, $R^2$), 1-step walk-forward diagnostic, Actual vs. Predicted scatter plot, residual histograms, and Random Forest feature importances. Whichever model has lower test MAE is automatically highlighted.
8. **Settings (`08_Settings.py`):** Adjust priority thresholds, fuel cost estimate, Random Forest trees/depth/test ratio, or OR-Tools search strategy/metaheuristic/time limit and save to apply across the app.

---

## ⚠️ Known Scope & Honest Limitations

- **Synthetic Demo Dataset:** The bundled `data/sample_dataset.csv` is synthetic demonstration data. Users should upload real campus collection logs in Dataset Management for live deployment.
- **Simulated Demonstration Coordinates:** Default campus latitudes and longitudes are simulated demonstration coordinates until field-verified GPS coordinates are entered in Location Management.
- **Straight-Line Haversine Distances:** Route distances and percentage savings are straight-line Haversine great-circle estimates, not road-network travel distances (road routing requires an external engine such as OSRM or Google Maps Distance Matrix API).
- **Vehicle Capacity (Future Enhancement):** The current Google OR-Tools model solves the single-vehicle Traveling Salesperson Problem (TSP). Multi-vehicle and payload capacity constraints (CVRP) are not enforced and are noted as a future enhancement.
- **Waste Category Share:** Because historical records measure total `waste_quantity_kg`, non-mixed waste categories in Waste Prediction apply indicative percentage shares on top of the trained total-waste ML forecast.
