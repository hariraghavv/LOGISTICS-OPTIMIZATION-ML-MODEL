import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR  = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from paths import DATASET_PATH, ENCODERS_PATH

CATEGORICAL_COLS = [
    "Route", "Traffic_Level", "Weather",
    "Bus_or_Truck_ID", "Driver_ID", "Distance_Bucket"
]

DELIVERY_FEATURES = [
    "Distance_km", "Traffic_Level", "Weather", "Stops",
    "Load_Ratio", "Month", "DayOfWeek", "IsWeekend",
    "Route", "Distance_Bucket"
]

DELAY_FEATURES = [
    "Distance_km", "Traffic_Level", "Weather", "Stops",
    "Load_Ratio", "Month", "DayOfWeek", "IsWeekend",
    "Route", "Distance_Bucket", "Inventory_Level", "Stock_Demand_Ratio"
]

DEMAND_FEATURES = [
    "Month", "DayOfWeek", "IsWeekend", "Inventory_Level",
    "Distance_km", "Route", "Load_Ratio", "Stock_Demand_Ratio"
]

TARGET_DELIVERY = "Delivery_Time_Hours"
TARGET_DELAY    = "Risk_Level"
TARGET_DEMAND   = "Demand"


def load_data(path=DATASET_PATH):
    df = pd.read_csv(path, parse_dates=["Date"])
    print(f"  Loaded {len(df):,} rows | {df.shape[1]} columns")
    return df


def clean_data(df):
    df = df.drop_duplicates()
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].fillna(df[col].mode()[0])
    for col in ["Distance_km", "Delay_Minutes", "Delivery_Time_Hours",
                "Inventory_Level", "Demand", "Stops",
                "Capacity", "Passengers_or_Load"]:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)
    print(f"  Cleaned: {len(df):,} rows | {df.isnull().sum().sum()} nulls")
    return df


def engineer_features(df):
    df["Date"]               = pd.to_datetime(df["Date"], errors="coerce")
    df["Month"]              = df["Date"].dt.month
    df["DayOfWeek"]          = df["Date"].dt.dayofweek
    df["IsWeekend"]          = (df["DayOfWeek"] >= 5).astype(int)
    df["Load_Ratio"]         = (
        df["Passengers_or_Load"] / df["Capacity"].replace(0, np.nan)
    ).fillna(0).clip(0, 1).round(4)
    df["Stock_Demand_Ratio"] = (
        df["Inventory_Level"] / df["Demand"].replace(0, np.nan)
    ).fillna(0).round(4)
    df["Distance_Bucket"]    = pd.cut(
        df["Distance_km"],
        bins=[0, 100, 300, 99999],
        labels=["Short", "Medium", "Long"]
    ).astype(str)
    print("  Features added: Month DayOfWeek IsWeekend Load_Ratio Stock_Demand_Ratio Distance_Bucket")
    return df


def encode_features(df, fit=True):
    encoders = {}
    if fit:
        for col in CATEGORICAL_COLS:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                encoders[col] = le
        joblib.dump(encoders, ENCODERS_PATH)
        print(f"  Encoders saved -> {ENCODERS_PATH}")
    else:
        if not os.path.exists(ENCODERS_PATH):
            raise FileNotFoundError(
                f"Encoders not found: {ENCODERS_PATH}\nRun train_models.py first."
            )
        encoders = joblib.load(ENCODERS_PATH)
        for col in CATEGORICAL_COLS:
            if col in df.columns and col in encoders:
                le = encoders[col]
                df[col] = df[col].astype(str).apply(
                    lambda x: int(le.transform([x])[0])
                    if x in le.classes_ else -1
                )
        print(f"  Encoders loaded -> {ENCODERS_PATH}")
    return df, encoders


def get_feature_sets(df):
    return (
        df[DELIVERY_FEATURES].copy(), df[TARGET_DELIVERY].copy(),
        df[DELAY_FEATURES].copy(),    df[TARGET_DELAY].copy(),
        df[DEMAND_FEATURES].copy(),   df[TARGET_DEMAND].copy()
    )


def preprocess_for_training(path=DATASET_PATH):
    df = load_data(path)
    df = clean_data(df)
    df = engineer_features(df)
    df, _ = encode_features(df, fit=True)
    return get_feature_sets(df)


def preprocess_for_inference(df_raw):
    df = df_raw.copy()
    df = clean_data(df)
    df = engineer_features(df)
    df, _ = encode_features(df, fit=False)
    return df


if __name__ == "__main__":
    sets  = preprocess_for_training()
    names = ["X_delivery", "y_delivery", "X_delay",
             "y_delay", "X_demand", "y_demand"]
    for name, s in zip(names, sets):
        print(f"  {name:15s} -> {s.shape}")