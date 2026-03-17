import os
import sys
import warnings
import numpy as np
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR  = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble        import (RandomForestRegressor,
                                     RandomForestClassifier,
                                     GradientBoostingRegressor)
from sklearn.metrics         import (mean_absolute_error,
                                     mean_squared_error,
                                     r2_score,
                                     accuracy_score,
                                     classification_report,
                                     confusion_matrix)

from paths              import (PLOTS_DIR,
                                 DELIVERY_MODEL_PATH,
                                 DELAY_MODEL_PATH,
                                 DEMAND_MODEL_PATH)
from data_preprocessing import (preprocess_for_training,
                                 DELIVERY_FEATURES,
                                 DELAY_FEATURES,
                                 DEMAND_FEATURES)

warnings.filterwarnings("ignore")
SEED = 42


def reg_metrics(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"\n  [{name}]")
    print(f"    MAE  : {mae:.4f}")
    print(f"    RMSE : {rmse:.4f}")
    print(f"    R2   : {r2:.4f}  ({'Excellent' if r2>0.90 else 'Good' if r2>0.75 else 'Fair'})")


def cv_score(model, X, y, task="regression"):
    sc   = "r2" if task == "regression" else "accuracy"
    vals = cross_val_score(model, X, y, cv=5, scoring=sc)
    print(f"  5-Fold CV ({sc}): mean={vals.mean():.4f}  std={vals.std():.4f}")


def top_features(model, cols, n=5):
    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1][:n]
    print(f"  Top {n} features:")
    for r, i in enumerate(idx, 1):
        bar = "█" * max(1, int(imp[i] * 40))
        print(f"    {r}. {cols[i]:<26} {imp[i]:.4f}  {bar}")


def save_plot(model, cols, title, fname):
    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1][:10]
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=imp[idx], y=[cols[i] for i in idx], palette="viridis", ax=ax)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, fname)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Plot saved -> {path}")


def train_delivery(X, y):
    print("\n" + "="*58)
    print("  MODEL 1  -  Delivery Time Prediction")
    print("  Algorithm : Random Forest Regressor")
    print("  Target    : Delivery_Time_Hours")
    print("="*58)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )
    model = RandomForestRegressor(
        n_estimators=150, max_depth=12,
        min_samples_split=5, min_samples_leaf=2,
        random_state=SEED, n_jobs=-1
    )
    print(f"\n  Training on {len(Xtr):,} rows ...")
    model.fit(Xtr, ytr)
    reg_metrics("Delivery Time", yte, model.predict(Xte))
    cv_score(model, X, y, "regression")
    top_features(model, list(X.columns))
    save_plot(model, list(X.columns),
              "Delivery Time - Feature Importance",
              "delivery_importance.png")
    joblib.dump(model, DELIVERY_MODEL_PATH)
    print(f"  Model saved -> {DELIVERY_MODEL_PATH}")
    return model


def train_delay(X, y):
    print("\n" + "="*58)
    print("  MODEL 2  -  Delay Risk Prediction")
    print("  Algorithm : Random Forest Classifier")
    print("  Target    : Risk_Level (0=Low 1=Medium 2=High)")
    print("="*58)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200, max_depth=15,
        min_samples_split=4, class_weight="balanced",
        random_state=SEED, n_jobs=-1
    )
    print(f"\n  Training on {len(Xtr):,} rows ...")
    model.fit(Xtr, ytr)
    yp  = model.predict(Xte)
    print(f"\n  Accuracy: {accuracy_score(yte, yp):.4f}")
    print(classification_report(yte, yp,
          target_names=["Low", "Medium", "High"]))
    cv_score(model, X, y, "classification")
    top_features(model, list(X.columns))
    cm  = confusion_matrix(yte, yp)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Low", "Medium", "High"],
                yticklabels=["Low", "Medium", "High"], ax=ax)
    ax.set_title("Delay Risk - Confusion Matrix",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    cp = os.path.join(PLOTS_DIR, "delay_confusion_matrix.png")
    fig.savefig(cp, dpi=120)
    plt.close(fig)
    print(f"  Confusion matrix -> {cp}")
    save_plot(model, list(X.columns),
              "Delay Risk - Feature Importance",
              "delay_importance.png")
    joblib.dump(model, DELAY_MODEL_PATH)
    print(f"  Model saved -> {DELAY_MODEL_PATH}")
    return model


def train_demand(X, y):
    print("\n" + "="*58)
    print("  MODEL 3  -  Demand / Inventory Forecast")
    print("  Algorithm : Gradient Boosting Regressor")
    print("  Target    : Demand (units)")
    print("="*58)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )
    model = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.08,
        max_depth=5, subsample=0.8, random_state=SEED
    )
    print(f"\n  Training on {len(Xtr):,} rows ...")
    model.fit(Xtr, ytr)
    reg_metrics("Demand Forecast", yte, model.predict(Xte))
    cv_score(model, X, y, "regression")
    top_features(model, list(X.columns))
    save_plot(model, list(X.columns),
              "Demand Forecast - Feature Importance",
              "demand_importance.png")
    joblib.dump(model, DEMAND_MODEL_PATH)
    print(f"  Model saved -> {DEMAND_MODEL_PATH}")
    return model


if __name__ == "__main__":
    print("\n" + "#"*58)
    print("  SUPPLY CHAIN AI  -  TRAINING PIPELINE")
    print("#"*58)

    print("\n  STEP 1  Loading & Preprocessing ...")
    Xdel, ydel, Xdly, ydly, Xdem, ydem = preprocess_for_training()

    print("\n  STEP 2  Training Models ...")
    train_delivery(Xdel, ydel)
    train_delay(Xdly, ydly)
    train_demand(Xdem, ydem)

    print("\n" + "#"*58)
    print("  ALL 3 MODELS TRAINED AND SAVED SUCCESSFULLY")
    print("#"*58)
    print("\n  Next:  python src/predict.py --demo\n")