import os
import sys
import argparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR  = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np
import pandas as pd
import joblib

from paths import (DATASET_PATH, PREDICTIONS_PATH,
                   DELIVERY_MODEL_PATH,
                   DELAY_MODEL_PATH,
                   DEMAND_MODEL_PATH)
from data_preprocessing import (load_data,
                                 preprocess_for_inference,
                                 DELIVERY_FEATURES,
                                 DELAY_FEATURES,
                                 DEMAND_FEATURES)

RISK = {0: "Low Risk   🟢", 1: "Medium Risk 🟡", 2: "High Risk   🔴"}


def load_models():
    for p in [DELIVERY_MODEL_PATH, DELAY_MODEL_PATH, DEMAND_MODEL_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Model not found: {p}\nRun python src/train_models.py first."
            )
    print("\n  Loading models ...")
    m1 = joblib.load(DELIVERY_MODEL_PATH)
    m2 = joblib.load(DELAY_MODEL_PATH)
    m3 = joblib.load(DEMAND_MODEL_PATH)
    print("  All 3 models loaded.")
    return m1, m2, m3


def print_prediction(sid, hrs, risk, demand):
    sep = "─" * 50
    print(f"\n  ┌{sep}┐")
    print(f"  │  Shipment ID        : {str(sid):<27}│")
    print(f"  │  Predicted Delivery : {hrs:.2f} hrs{'':<21}│")
    print(f"  │  Delay Risk         : {risk:<27}│")
    print(f"  │  Predicted Demand   : {int(demand)} units{'':<22}│")
    print(f"  └{sep}┘")


def batch_predict(path=DATASET_PATH, n=5):
    m1, m2, m3 = load_models()
    df_raw = load_data(path)
    df     = preprocess_for_inference(df_raw)
    hrs    = m1.predict(df[DELIVERY_FEATURES])
    risk   = m2.predict(df[DELAY_FEATURES])
    dem    = m3.predict(df[DEMAND_FEATURES])
    out    = df_raw.copy().reset_index(drop=True)
    out["Pred_Delivery_Hours"] = hrs.round(2)
    out["Pred_Risk_Level"]     = risk.astype(int)
    out["Pred_Risk_Label"]     = [RISK[int(r)] for r in risk]
    out["Pred_Demand_Units"]   = dem.round(0).astype(int)
    print(f"\n{'='*58}")
    print("  SUPPLY CHAIN AI  -  BATCH PREDICTIONS")
    print(f"{'='*58}")
    print(f"  Total: {len(out):,}  |  Showing {n}\n")
    for _, row in out.head(n).iterrows():
        print_prediction(
            row.get("Shipment_ID", "N/A"),
            row["Pred_Delivery_Hours"],
            row["Pred_Risk_Label"],
            row["Pred_Demand_Units"]
        )
    print(f"\n  Avg Delivery : {out['Pred_Delivery_Hours'].mean():.2f} hrs")
    print(f"  Avg Demand   : {out['Pred_Demand_Units'].mean():.0f} units")
    print(f"  Risk Breakdown:")
    for lbl, cnt in out["Pred_Risk_Label"].value_counts().items():
        print(f"    {lbl:<22} : {cnt:>5}  ({cnt/len(out)*100:.1f}%)")
    out.to_csv(PREDICTIONS_PATH, index=False)
    print(f"\n  Saved -> {PREDICTIONS_PATH}\n")
    return out


def demo_predict():
    m1, m2, m3 = load_models()
    sample = pd.DataFrame([{
        "Shipment_ID":         1001,
        "Date":                "2024-06-15",
        "Route":               "Route_B",
        "Distance_km":         320,
        "Traffic_Level":       "High",
        "Weather":             "Rainy",
        "Stops":               7,
        "Bus_or_Truck_ID":     "VH_005",
        "Driver_ID":           "DR_012",
        "Passengers_or_Load":  140,
        "Capacity":            180,
        "Inventory_Level":     450,
        "Demand":              380,
        "Delay_Minutes":       0,
        "Delivery_Time_Hours": 0,
        "Risk_Level":          0,
        "On_Time":             0
    }])
    df  = preprocess_for_inference(sample)
    hrs = float(m1.predict(df[DELIVERY_FEATURES])[0])
    rc  = int(m2.predict(df[DELAY_FEATURES])[0])
    dem = float(m3.predict(df[DEMAND_FEATURES])[0])
    print(f"\n{'='*58}")
    print("  SUPPLY CHAIN AI  -  SINGLE SHIPMENT DEMO")
    print(f"{'='*58}")
    print("  Input: Route_B | 320km | High traffic | Rainy | 7 stops")
    print_prediction(1001, hrs, RISK[rc], dem)
    print("  INSIGHTS:")
    if hrs > 6:
        print("   Long delivery - consider faster route.")
    if rc == 2:
        print("   HIGH risk - alert driver and dispatcher now.")
    elif rc == 1:
        print("   Medium risk - monitor this shipment.")
    if dem > 700:
        print("   High demand - replenish stock soon.")
    if sample["Inventory_Level"].iloc[0] < dem:
        print("   WARNING: Inventory below demand - reorder now!")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--file", type=str, default=DATASET_PATH)
    parser.add_argument("--n",   type=int, default=5)
    args = parser.parse_args()
    if args.demo:
        demo_predict()
    else:
        batch_predict(path=args.file, n=args.n)

