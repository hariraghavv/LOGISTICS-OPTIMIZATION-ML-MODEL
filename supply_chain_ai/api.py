import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR  = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from flask import Flask, request, jsonify  # type: ignore
from flask_cors import CORS                # type: ignore
import pandas as pd                        # type: ignore

from predict            import load_models                 # type: ignore
from data_preprocessing import (preprocess_for_inference,  # type: ignore
                                 DELIVERY_FEATURES,
                                 DELAY_FEATURES,
                                 DEMAND_FEATURES)

# ── Start Flask App ────────────────────────────────────────
app = Flask(__name__)   # ← __name__ has TWO underscores on each side
CORS(app)               # ← THIS MUST BE HERE — allows web app to connect
                        #   without this browser will block all requests

RISK       = {0: "Low Risk",  1: "Medium Risk",  2: "High Risk"}
RISK_EMOJI = {0: "🟢",        1: "🟡",            2: "🔴"}

# ── Load Models Once When API Starts ──────────────────────
print("\n  Loading ML models ...")
try:
    m1, m2, m3 = load_models()
    print("  All 3 models loaded. API is ready.\n")
except FileNotFoundError as e:
    print(f"\n  ERROR: {e}")
    print("  Run python src/train_models.py first.\n")
    sys.exit(1)


# ===========================================================
# ROUTE 1 — Home
# URL    : http://YOUR_IP:5000/
# METHOD : GET
# USE    : Check if API is running
# ===========================================================
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status"  : "running",
        "message" : "Supply Chain AI API is live and ready",
        "routes"  : {
            "GET  /"        : "Check if API is running",
            "GET  /demo"    : "See a demo prediction",
            "POST /predict" : "Send shipment details and get prediction"
        }
    })


# ===========================================================
# ROUTE 2 — Single Prediction
# URL    : http://YOUR_IP:5000/predict
# METHOD : POST
# USE    : Frontend sends shipment details
#          gets prediction back
# ===========================================================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({
                "success": False,
                "error"  : "No data received. Send JSON data."
            }), 400

        sample = pd.DataFrame([{
            "Shipment_ID":         data.get("shipment_id",         1001),
            "Date":                data.get("date",                "2024-06-15"),
            "Route":               data.get("route",               "Route_A"),
            "Distance_km":         int(data.get("distance_km",     100)),
            "Traffic_Level":       data.get("traffic_level",       "Low"),
            "Weather":             data.get("weather",             "Clear"),
            "Stops":               int(data.get("stops",           3)),
            "Bus_or_Truck_ID":     data.get("vehicle_id",          "VH_001"),
            "Driver_ID":           data.get("driver_id",           "DR_001"),
            "Passengers_or_Load":  int(data.get("load",            50)),
            "Capacity":            int(data.get("capacity",        180)),
            "Inventory_Level":     int(data.get("inventory_level", 500)),
            "Demand":              0,
            "Delay_Minutes":       0,
            "Delivery_Time_Hours": 0,
            "Risk_Level":          0,
            "On_Time":             0,
        }])

        df  = preprocess_for_inference(sample)
        hrs = float(m1.predict(df[DELIVERY_FEATURES])[0])
        rc  = int(m2.predict(df[DELAY_FEATURES])[0])
        dem = float(m3.predict(df[DEMAND_FEATURES])[0])

        insights = []
        inv = int(data.get("inventory_level", 500))

        if hrs > 8:
            insights.append("Very long delivery - consider re-routing.")
        elif hrs > 5:
            insights.append("Above average delivery time - inform driver.")
        if rc == 2:
            insights.append("HIGH RISK - alert driver and dispatcher now.")
        elif rc == 1:
            insights.append("Medium risk - monitor this shipment actively.")
        if dem > 700:
            insights.append("High demand forecast - start replenishment.")
        if inv < dem:
            insights.append(
                f"WARNING: Stock ({inv}) is below "
                f"predicted demand ({int(dem)}) - reorder now!"
            )
        if len(insights) == 0:
            insights.append("All metrics healthy. No action needed.")

        return jsonify({
            "success"          : True,
            "shipment_id"      : data.get("shipment_id", 1001),
            "delivery_hours"   : round(hrs, 2),
            "risk_level"       : rc,
            "risk_label"       : RISK[rc],
            "risk_emoji"       : RISK_EMOJI[rc],
            "predicted_demand" : int(dem),
            "insights"         : insights
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error"  : str(e)
        }), 500


# ===========================================================
# ROUTE 3 — Demo Prediction
# URL    : http://YOUR_IP:5000/demo
# METHOD : GET
# USE    : Quick test without sending any data
# ===========================================================
@app.route("/demo", methods=["GET"])
def demo():
    try:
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
            "Demand":              0,
            "Delay_Minutes":       0,
            "Delivery_Time_Hours": 0,
            "Risk_Level":          0,
            "On_Time":             0,
        }])

        df  = preprocess_for_inference(sample)
        hrs = float(m1.predict(df[DELIVERY_FEATURES])[0])
        rc  = int(m2.predict(df[DELAY_FEATURES])[0])
        dem = float(m3.predict(df[DEMAND_FEATURES])[0])

        return jsonify({
            "success"          : True,
            "shipment_id"      : 1001,
            "delivery_hours"   : round(hrs, 2),
            "risk_level"       : rc,
            "risk_label"       : RISK[rc],
            "risk_emoji"       : RISK_EMOJI[rc],
            "predicted_demand" : int(dem),
            "note"             : "Demo prediction with hardcoded values"
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error"  : str(e)
        }), 500


# ===========================================================
# START THE API
# host = "0.0.0.0" → accept connections from any laptop
# port = 5000      → port number
# ===========================================================
if __name__ == "__main__":
    print("=" * 50)
    print("  SUPPLY CHAIN AI  -  API SERVER")
    print("=" * 50)
    print("  Find your IP:")
    print("  Windows  : ipconfig in terminal")
    print("  Mac/Linux: ifconfig in terminal")
    print("")
    print("  Give this URL to other person:")
    print("  http://YOUR_IP_ADDRESS:5000/predict")
    print("=" * 50)
    app.run(
        host  = "0.0.0.0",
        port  = 5000,
        debug = True
    )