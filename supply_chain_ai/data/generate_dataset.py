import os
import sys
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# This line tells Python: go up one folder from data/, then go into src/
# So it can find paths.py
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR  = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC_DIR)

from paths import DATASET_PATH

np.random.seed(42)
random.seed(42)
N = 2000

ROUTES   = ["Route_A", "Route_B", "Route_C", "Route_D", "Route_E"]
TRAFFIC  = ["Low", "Medium", "High"]
WEATHER  = ["Clear", "Rainy", "Foggy", "Stormy"]
VEHICLES = [f"VH_{i:03d}" for i in range(1, 31)]
DRIVERS  = [f"DR_{i:03d}" for i in range(1, 51)]

dates    = [datetime(2023,1,1) + timedelta(days=random.randint(0,364)) for _ in range(N)]
dist     = np.random.randint(10, 500, N)
traffic  = np.random.choice(TRAFFIC,  N, p=[0.40, 0.35, 0.25])
weather  = np.random.choice(WEATHER,  N, p=[0.55, 0.25, 0.12, 0.08])
stops    = np.random.randint(1, 15, N)
capacity = np.random.randint(50, 200, N)
load     = np.array([random.randint(10, int(c)) for c in capacity])
inv      = np.random.randint(100, 1000, N)
demand   = np.random.randint(50, 900, N)

tp = {"Low": 0, "Medium": 15, "High": 40}
wp = {"Clear": 0, "Rainy": 20, "Foggy": 30, "Stormy": 60}

delay = np.clip(
    np.array([tp[t] for t in traffic])
    + np.array([wp[w] for w in weather])
    + stops * 2
    + (load / capacity) * 10
    + np.random.normal(0, 10, N),
    0, None
).round(1)

delivery_hrs = np.clip(
    dist / 60 + delay / 60 + np.random.normal(0, 0.5, N),
    0.5, None
).round(2)

risk    = np.where(delay < 15, 0, np.where(delay < 45, 1, 2))
on_time = (delay < 30).astype(int)

df = pd.DataFrame({
    "Shipment_ID":         range(1001, 1001 + N),
    "Date":                [d.strftime("%Y-%m-%d") for d in dates],
    "Route":               np.random.choice(ROUTES, N),
    "Distance_km":         dist,
    "Traffic_Level":       traffic,
    "Weather":             weather,
    "Stops":               stops,
    "Bus_or_Truck_ID":     np.random.choice(VEHICLES, N),
    "Driver_ID":           np.random.choice(DRIVERS, N),
    "Passengers_or_Load":  load,
    "Capacity":            capacity,
    "Inventory_Level":     inv,
    "Demand":              demand,
    "Delay_Minutes":       delay,
    "Delivery_Time_Hours": delivery_hrs,
    "Risk_Level":          risk,
    "On_Time":             on_time,
})

df.to_csv(DATASET_PATH, index=False)
print(f"Dataset saved -> {DATASET_PATH}")
print(f"Rows: {len(df)}  Columns: {len(df.columns)}")
print(df.head(3).to_string())

