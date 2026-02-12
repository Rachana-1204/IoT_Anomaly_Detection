import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ==============================
# PATH CONFIG
# ==============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "Network_dataset_1.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
SCALER_PATH = os.path.join(ARTIFACTS_DIR, "scaler.pkl")

TARGET_COLUMN = "label"   # change ONLY if dataset uses different name

os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def main():
    print("[INFO] Loading dataset...")
    df = pd.read_csv(RAW_DATA_PATH)

    print("[INFO] Cleaning data...")
    df = df.drop_duplicates()
    df = df.dropna(axis=1, how="all")

    # Handle missing values safely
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
        raise Exception(f"Target column '{TARGET_COLUMN}' not found")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    print("[INFO] Scaling features...")
    scaler = StandardScaler()
    scaler.fit(X)

    # SAVE ONLY SCALER (NO HUGE CSV)
    joblib.dump(scaler, SCALER_PATH)

    print(f"[SUCCESS] Scaler saved → {SCALER_PATH}")
    print("[DONE] Preprocessing completed successfully")

if __name__ == "__main__":
    main()

