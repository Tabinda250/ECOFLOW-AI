"""
Generates data/sample_dataset.csv — a realistic 180-day waste dataset.
Run once: python generate_dataset.py
"""

import os
import numpy as np
import pandas as pd
from datetime import date, timedelta

np.random.seed(42)

START = date(2024, 6, 1)
END   = date(2024, 11, 30)
DAYS  = (END - START).days + 1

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

# (base_weekday, base_weekend, noise_std, mon_fri_boost, weekend_spike)
LOCATION_PARAMS = {
    "College Canteen":      dict(wd=20.0, we=12.0, std=3.5, mf=4.0,  ws=0.0),
    "Main Academic Block":  dict(wd=11.0, we=4.0,  std=2.0, mf=0.0,  ws=0.0),
    "Library":              dict(wd=5.5,  we=2.5,  std=1.2, mf=0.0,  ws=0.0),
    "Boys Hostel":          dict(wd=14.0, we=14.0, std=2.5, mf=0.0,  ws=0.0),
    "Girls Hostel":         dict(wd=11.5, we=11.5, std=2.2, mf=0.0,  ws=0.0),
    "Parking Area":         dict(wd=4.0,  we=2.5,  std=1.0, mf=0.0,  ws=0.0),
    "Sports Ground":        dict(wd=5.0,  we=9.0,  std=1.8, mf=0.0,  ws=2.5),
    "Administrative Block": dict(wd=6.5,  we=1.5,  std=1.3, mf=0.0,  ws=0.0),
}

# Monthly scaling factors (Jun–Nov)
MONTHLY_SCALE = {6: 1.00, 7: 1.05, 8: 1.10, 9: 1.08, 10: 1.03, 11: 0.95}

# Temperature and rainfall by month (approximate Bangalore values)
WEATHER = {
    6:  dict(temp_mu=24.5, temp_std=1.5, rain_mu=90,  rain_std=40),
    7:  dict(temp_mu=23.0, temp_std=1.2, rain_mu=110, rain_std=50),
    8:  dict(temp_mu=23.5, temp_std=1.3, rain_mu=140, rain_std=55),
    9:  dict(temp_mu=24.0, temp_std=1.5, rain_mu=200, rain_std=65),
    10: dict(temp_mu=24.5, temp_std=1.5, rain_mu=175, rain_std=60),
    11: dict(temp_mu=23.0, temp_std=1.5, rain_mu=55,  rain_std=30),
}

rows = []

for day_offset in range(DAYS):
    current_date = START + timedelta(days=day_offset)
    dow          = current_date.weekday()          # 0=Mon … 6=Sun
    month        = current_date.month
    is_weekend   = int(dow >= 5)
    day_name     = current_date.strftime("%A")
    mscale       = MONTHLY_SCALE[month]
    weather      = WEATHER[month]

    temp = round(np.random.normal(weather["temp_mu"], weather["temp_std"]), 1)
    rain = max(0.0, round(np.random.normal(weather["rain_mu"] / 30, weather["rain_std"] / 30), 1))

    for loc in LOCATIONS:
        p = LOCATION_PARAMS[loc]

        if is_weekend:
            base = p["we"]
        else:
            base = p["wd"]
            # Monday and Friday boost for canteen
            if dow in (0, 4):
                base += p["mf"]

        # Weekend spike (Sports Ground)
        if is_weekend:
            base += p["ws"]

        # Monthly scaling
        base *= mscale

        # Gaussian noise
        waste = max(0.1, np.random.normal(base, p["std"]))
        waste = round(waste, 2)

        rows.append({
            "date":               current_date.strftime("%Y-%m-%d"),
            "location":           loc,
            "waste_quantity_kg":  waste,
            "day_of_week":        day_name,
            "month":              month,
            "is_weekend":         is_weekend,
            "temperature_celsius": temp,
            "rainfall_mm":        rain,
        })

df = pd.DataFrame(rows)

total_rows   = len(df)
n_missing    = int(total_rows * 0.03)
n_outliers   = int(total_rows * 0.02)

# Inject ~3% missing values in waste_quantity_kg
missing_idx = np.random.choice(df.index, size=n_missing, replace=False)
df.loc[missing_idx, "waste_quantity_kg"] = np.nan

# Inject ~2% outliers (very high values)
outlier_idx = np.random.choice(df[df["waste_quantity_kg"].notna()].index, size=n_outliers, replace=False)
for idx in outlier_idx:
    loc  = df.loc[idx, "location"]
    high = LOCATION_PARAMS[loc]["wd"] * np.random.uniform(2.5, 4.0)
    df.loc[idx, "waste_quantity_kg"] = round(high, 2)

# Shuffle rows lightly (keep mostly date-ordered but mix locations)
df = df.sort_values(["date", "location"]).reset_index(drop=True)

out_path = os.path.join(os.path.dirname(__file__), "sample_dataset.csv")
df.to_csv(out_path, index=False)
print(f"Generated {len(df)} rows → {out_path}")
