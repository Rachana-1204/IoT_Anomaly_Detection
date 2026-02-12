import pandas as pd
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# -----------------------------
# LOAD DATA
# -----------------------------
DATA_PATH = r"C:\Users\RACHANA R\Desktop\IoT_Anomaly_Detection\data\processed\processed_data.csv"
df = pd.read_csv(DATA_PATH)

# -----------------------------
# SELECT CORRECT 5 FEATURES
# (MATCH CSV COLUMN NAMES)
# -----------------------------
FEATURES = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "src_pkts",
    "dst_pkts"
]

print("Using features:", FEATURES)

X = df[FEATURES].astype("float32").values

# -----------------------------
# BUILD AUTOENCODER (5 FEATURES)
# -----------------------------
input_dim = X.shape[1]  # MUST BE 5

input_layer = Input(shape=(input_dim,))
encoded = Dense(32, activation="relu")(input_layer)
encoded = Dense(16, activation="relu")(encoded)

decoded = Dense(32, activation="relu")(encoded)
output_layer = Dense(input_dim, activation="linear")(decoded)

autoencoder = Model(input_layer, output_layer)
autoencoder.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="mse"
)

# -----------------------------
# TRAIN
# -----------------------------
autoencoder.fit(
    X, X,
    epochs=10,
    batch_size=256,
    validation_split=0.1,
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
    verbose=1
)

# -----------------------------
# SAVE MODEL
# -----------------------------
autoencoder.save(
    r"C:\Users\RACHANA R\Desktop\IoT_Anomaly_Detection\artifacts\autoencoder.h5"
)

print("✅ 5-feature autoencoder trained & saved successfully")
