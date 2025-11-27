import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def fit_global_scaler(dfs, feature_cols):
    """
    Fit a single MinMaxScaler on all stocks combined.
    dfs: list of DataFrames (each already with indicators)
    """
    all_features = []
    for df in dfs:
        all_features.append(df[feature_cols].values)
    all_features = np.vstack(all_features)

    scaler = MinMaxScaler()
    scaler.fit(all_features)
    return scaler


def create_sequences(features_scaled, target_raw, seq_length=60):
    """
    features_scaled: np.array of shape (N, num_features)
    target_raw: 1D array of raw Close prices (length N)
    """
    X, y = [], []
    for i in range(seq_length, len(features_scaled)):
        X.append(features_scaled[i - seq_length:i])
        y.append(target_raw[i])   # raw close
    return np.array(X), np.array(y)
