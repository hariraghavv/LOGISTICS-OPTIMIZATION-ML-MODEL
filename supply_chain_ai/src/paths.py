import os

BASE_DIR            = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR            = os.path.join(BASE_DIR, "data")
MODELS_DIR          = os.path.join(BASE_DIR, "models")
PLOTS_DIR           = os.path.join(BASE_DIR, "plots")
SRC_DIR             = os.path.join(BASE_DIR, "src")
DATASET_PATH        = os.path.join(DATA_DIR,   "logistics_dataset.csv")
PREDICTIONS_PATH    = os.path.join(DATA_DIR,   "predictions_output.csv")
ENCODERS_PATH       = os.path.join(MODELS_DIR, "label_encoders.pkl")
DELIVERY_MODEL_PATH = os.path.join(MODELS_DIR, "delivery_time_model.pkl")
DELAY_MODEL_PATH    = os.path.join(MODELS_DIR, "delay_prediction_model.pkl")
DEMAND_MODEL_PATH   = os.path.join(MODELS_DIR, "demand_forecast_model.pkl")

for _d in [DATA_DIR, MODELS_DIR, PLOTS_DIR]:
    os.makedirs(_d, exist_ok=True)