import os
import pandas as pd
import numpy as np
import joblib

from utils.preprocessing import fit_global_scaler, create_sequences

IND_DIR = "data/indicators"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

feature_cols = [
    "Open", "High", "Low", "Close", "Volume",
    "MA_10", "MA_20", "EMA_10", "EMA_20",
    "RSI", "MACD", "MACD_signal", "MACD_diff",
    "BB_high", "BB_low", "BB_mid", "Returns", "Volatility",
]

# 1) Load all indicator dataframes
stock_dfs = []
files = [f for f in os.listdir(IND_DIR) if f.endswith(".csv")]

for file in files:
    path = os.path.join(IND_DIR, file)
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    stock_dfs.append(df)

# 2) Fit ONE global scaler on all stocks combined
from utils.preprocessing import fit_global_scaler
scaler = fit_global_scaler(stock_dfs, feature_cols)

# Save scaler for prediction step
joblib.dump(scaler, os.path.join(OUT_DIR, "feature_scaler.pkl"))
print("Saved global scaler → data/processed/feature_scaler.pkl")

# 3) Create sequences per stock using the same scaler
all_X = []
all_y = []

for df, file in zip(stock_dfs, files):
    print(f"Creating sequences for {file}...")

    features = df[feature_cols].values             # (N, 18)
    features_scaled = scaler.transform(features)   # scale with global scaler
    target_close = df["Close"].values              # raw close price

    X, y = create_sequences(features_scaled, target_close, seq_length=60)

    all_X.append(X)
    all_y.append(y)

# 4) Combine all into universal dataset
X_all = np.concatenate(all_X, axis=0)
y_all = np.concatenate(all_y, axis=0)

os.makedirs(OUT_DIR, exist_ok=True)
np.save(os.path.join(OUT_DIR, "X.npy"), X_all)
np.save(os.path.join(OUT_DIR, "y.npy"), y_all)

print("Saved X.npy and y.npy to data/processed/")
print("Final shapes:", X_all.shape, y_all.shape)
