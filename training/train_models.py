import pandas as pd
import numpy as np
import os
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from models.autoencoder import build_autoencoder
from models.isolation_forest import build_isolation_forest
from models.xgboost_model import build_xgboost

# ==============================
# PATH CONFIG
# ==============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "Network_dataset_1.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

SCALER_PATH = os.path.join(ARTIFACTS_DIR, "scaler.pkl")
AUTOENCODER_PATH = os.path.join(ARTIFACTS_DIR, "autoencoder.h5")
IFOREST_PATH = os.path.join(ARTIFACTS_DIR, "isolation_forest.pkl")
XGBOOST_PATH = os.path.join(ARTIFACTS_DIR, "xgboost.pkl")

TARGET_COLUMN = "label"

def main():
    print("[INFO] Loading dataset...")
    df = pd.read_csv(RAW_DATA_PATH)

    print("[INFO] Basic cleaning...")
    df = df.drop_duplicates()
    df = df.dropna(axis=1, how="all")

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str)
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

    print("[INFO] Encoding categorical features...")
    for col in df.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    if TARGET_COLUMN not in df.columns:
        raise Exception("Target column not found")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    print("[INFO] Loading scaler...")
    scaler = joblib.load(SCALER_PATH)
    X_scaled = scaler.transform(X)

    # ==============================
    # AUTOENCODER (NORMAL ONLY)
    # ==============================
    print("[INFO] Training Autoencoder...")
    X_normal = X_scaled[y == 0]

    autoencoder = build_autoencoder(X_normal.shape[1])
    autoencoder.fit(
        X_normal, X_normal,
        epochs=10,
        batch_size=256,
        validation_split=0.1,
        verbose=1
    )
    autoencoder.save(AUTOENCODER_PATH)
    print("[SUCCESS] Autoencoder saved")

    # ==============================
    # ISOLATION FOREST
    # ==============================
    print("[INFO] Training Isolation Forest...")
    iforest = build_isolation_forest()
    iforest.fit(X_scaled)
    joblib.dump(iforest, IFOREST_PATH)
    print("[SUCCESS] Isolation Forest saved")

    # ==============================
    # XGBOOST
    # ==============================
    print("[INFO] Training XGBoost...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    xgb_model = build_xgboost()
    xgb_model.fit(X_train, y_train)
    joblib.dump(xgb_model, XGBOOST_PATH)
    print("[SUCCESS] XGBoost saved")

    print("\n[INFO] XGBoost Evaluation:")
    print(classification_report(y_test, xgb_model.predict(X_test)))

    print("[DONE] Training completed successfully")

if __name__ == "__main__":
    main()
