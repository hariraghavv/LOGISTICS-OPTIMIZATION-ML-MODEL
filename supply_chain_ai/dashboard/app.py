import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR  = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import pandas as pd
from predict            import load_models, print_prediction
from data_preprocessing import (preprocess_for_inference,
                                 DELIVERY_FEATURES,
                                 DELAY_FEATURES,
                                 DEMAND_FEATURES)

RISK = {0: "Low Risk   🟢", 1: "Medium Risk 🟡", 2: "High Risk   🔴"}

BANNER = """
╔══════════════════════════════════════════════════════╗
║    SUPPLY CHAIN & LOGISTICS AI  -  DASHBOARD         ║
║    Machine Learning  |  Python  |  scikit-learn      ║
╠══════════════════════════════════════════════════════╣
║  Model 1 : Delivery Time      (RF Regressor)         ║
║  Model 2 : Delay Risk         (RF Classifier)        ║
║  Model 3 : Demand Forecast    (Gradient Boosting)    ║
╚══════════════════════════════════════════════════════╝
"""


def ask(label, cast_fn, hint=""):
    while True:
        try:
            raw = input(f"  {label} [{hint}] : ").strip()
            return cast_fn(raw)
        except (ValueError, TypeError):
            print(f"    Invalid. Expected: {hint}")


def collect():
    print("\n  Enter Shipment Details\n  " + "─"*44)
    return pd.DataFrame([{
        "Shipment_ID":         ask("Shipment ID",     str, "e.g. 2001"),
        "Date":                ask("Date YYYY-MM-DD", str, "e.g. 2024-09-10"),
        "Route":               ask("Route",           str, "Route_A/B/C/D/E"),
        "Distance_km":         ask("Distance km",     int, "10-500"),
        "Traffic_Level":       ask("Traffic Level",   str, "Low/Medium/High"),
        "Weather":             ask("Weather",         str, "Clear/Rainy/Foggy/Stormy"),
        "Stops":               ask("Stops",           int, "1-15"),
        "Bus_or_Truck_ID":     ask("Vehicle ID",      str, "e.g. VH_001"),
        "Driver_ID":           ask("Driver ID",       str, "e.g. DR_007"),
        "Passengers_or_Load":  ask("Load",            int, "units"),
        "Capacity":            ask("Capacity",        int, "max units"),
        "Inventory_Level":     ask("Inventory Level", int, "current stock"),
        "Demand":              0,
        "Delay_Minutes":       0,
        "Delivery_Time_Hours": 0,
        "Risk_Level":          0,
        "On_Time":             0,
    }])


def run_prediction(df_raw, m1, m2, m3):
    try:
        df = preprocess_for_inference(df_raw)
    except Exception as e:
        print(f"\n  ERROR: {e}\n")
        return
    hrs = float(m1.predict(df[DELIVERY_FEATURES])[0])
    rc  = int(m2.predict(df[DELAY_FEATURES])[0])
    dem = float(m3.predict(df[DEMAND_FEATURES])[0])
    print("\n  Prediction Complete!")
    print_prediction(df_raw["Shipment_ID"].iloc[0], hrs, RISK[rc], dem)
    inv = df_raw["Inventory_Level"].iloc[0]
    ct  = 0
    print("  INSIGHTS:")
    if hrs > 8:
        print("   Very long delivery - consider re-routing.")
        ct += 1
    elif hrs > 5:
        print("   Above average delivery time.")
        ct += 1
    if rc == 2:
        print("   HIGH RISK - alert driver and dispatcher now.")
        ct += 1
    elif rc == 1:
        print("   Medium risk - monitor actively.")
        ct += 1
    if dem > 700:
        print("   High demand - start replenishment.")
        ct += 1
    if inv < dem:
        print(f"   WARNING: Stock({int(inv)}) < Demand({int(dem)}) - reorder now!")
        ct += 1
    if ct == 0:
        print("   All metrics healthy. No action needed. ✅")
    print()


def demo_shipment():
    return pd.DataFrame([{
        "Shipment_ID":         "DEMO-001",
        "Date":                "2024-08-22",
        "Route":               "Route_D",
        "Distance_km":         275,
        "Traffic_Level":       "High",
        "Weather":             "Stormy",
        "Stops":               9,
        "Bus_or_Truck_ID":     "VH_017",
        "Driver_ID":           "DR_034",
        "Passengers_or_Load":  160,
        "Capacity":            180,
        "Inventory_Level":     300,
        "Demand":              0,
        "Delay_Minutes":       0,
        "Delivery_Time_Hours": 0,
        "Risk_Level":          0,
        "On_Time":             0,
    }])


def run():
    print(BANNER)
    print("  Loading ML models ...")
    try:
        m1, m2, m3 = load_models()
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    while True:
        print("\n" + "─"*58)
        print("  1 - New shipment prediction")
        print("  2 - Run demo shipment")
        print("  q - Quit")
        print("─"*58)
        c = input("  Choice: ").strip().lower()
        if c == "q":
            print("\n  Goodbye!\n")
            break
        elif c == "1":
            run_prediction(collect(), m1, m2, m3)
        elif c == "2":
            df = demo_shipment()
            print("  Demo: Route_D | 275km | High | Stormy | 9 stops")
            run_prediction(df, m1, m2, m3)
        else:
            print("  Type 1, 2 or q")


if __name__ == "__main__":
    run()