# EcoFlow AI — Configuration & Constants

APP_NAME = "EcoFlow AI"
APP_VERSION = "1.0.0"
APP_SUBTITLE = "Intelligent Waste Prediction & Smart Collection Management"

# --- Locations ---
LOCATIONS = [
    "College Canteen",
    "Main Academic Block",
    "Library",
    "Boys Hostel",
    "Girls Hostel",
    "Parking Area",
    "Sports Ground",
    "Administrative Block",
]

# Demonstration campus coordinates (lat, lon) — calibrated prototype layout for simulation
COORDINATES_STATUS = "Demonstration / Simulation Coordinates (Field GPS verification pending)"
LOCATION_COORDS = {
    "College Canteen":      (12.9716, 77.5946),
    "Main Academic Block":  (12.9720, 77.5952),
    "Library":              (12.9712, 77.5958),
    "Boys Hostel":          (12.9705, 77.5940),
    "Girls Hostel":         (12.9708, 77.5935),
    "Parking Area":         (12.9725, 77.5930),
    "Sports Ground":        (12.9700, 77.5965),
    "Administrative Block": (12.9730, 77.5948),
}

# Color palette
COLORS = {
    "primary":    "#123D32",
    "secondary":  "#16866A",
    "background": "#F7F8F3",
    "dark":       "#14251F",
    "accent":     "#C5A66A",
    "light":      "#E8EDE4",
    "white":      "#FFFFFF",
    "danger":     "#E05252",
    "warning":    "#E09332",
    "success":    "#16866A",
    "info":       "#5285E0",
}

# Location color map for charts
LOCATION_COLORS = {
    "College Canteen":      "#16866A",
    "Main Academic Block":  "#123D32",
    "Library":              "#C5A66A",
    "Boys Hostel":          "#5285E0",
    "Girls Hostel":         "#E05252",
    "Parking Area":         "#E09332",
    "Sports Ground":        "#8B5CF6",
    "Administrative Block": "#14251F",
}

# Required CSV columns
REQUIRED_COLUMNS = ["date", "location", "waste_quantity_kg"]

# All expected columns
EXPECTED_COLUMNS = [
    "date",
    "location",
    "waste_quantity_kg",
    "day_of_week",
    "month",
    "is_weekend",
    "temperature_celsius",
    "rainfall_mm",
]

# Feature columns used by ML models
FEATURE_COLUMNS = [
    "day_of_week_num",
    "month_num",
    "is_weekend",
    "location_encoded",
    "lag_1",
    "lag_7",
    "rolling_7_mean",
]

# Model names
MODEL_NAMES = {
    "lr": "Linear Regression",
    "rf": "Random Forest",
}

# Route optimizer defaults
ROUTE_DEFAULTS = {
    "time_limit_seconds": 10,
    "vehicle_capacity_kg": 500,
    "priority_threshold_kg": 5.0,
}

# Dashboard refresh interval (seconds)
REFRESH_INTERVAL = 300

# Outlier IQR multiplier
OUTLIER_IQR_FACTOR = 3.0

# Train/test split ratio
TEST_RATIO = 0.2

# Sample data path (relative to project root)
SAMPLE_DATA_PATH = "data/sample_dataset.csv"
