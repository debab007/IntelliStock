import numpy as np
from sklearn.preprocessing import RobustScaler


def fit_global_scaler(dfs, feature_cols):
    """
    Fit a single RobustScaler on the supplied dataframes (training data only).

    RobustScaler uses median / IQR rather than global min/max, making it
    resistant to the large price-level outliers that occur in 10-year equity
    series and to future data leakage when called with training-period rows.
    """
    all_features = np.vstack([df[feature_cols].values for df in dfs])
    scaler = RobustScaler()
    scaler.fit(all_features)
    return scaler


def create_sequences(features_scaled, close_prices, seq_length=60,
                     horizons=(5, 22), cls_thresholds=None):
    """
    Build sliding-window sequences with multi-task targets.

    Returns:
        X      : (N, seq_length, n_features)  — input sequences
        y_reg  : (N, len(horizons))            — cumulative log-returns (regression)
        y_cls  : (N, len(horizons))  int32     — 3-class direction: 0=NEUTRAL, 1=UP, 2=DOWN
    """
    if cls_thresholds is None:
        # 1% threshold for 5-day, 2.5% for 22-day (covers transaction costs + noise floor)
        cls_thresholds = [0.01, 0.025]
    max_h = max(horizons)
    X, y_reg = [], []
    for i in range(seq_length, len(features_scaled) - max_h + 1):
        X.append(features_scaled[i - seq_length:i])
        last_close = close_prices[i - 1]
        targets = [
            float(np.log(close_prices[i + h - 1] / last_close))
            for h in horizons
        ]
        y_reg.append(targets)
    X     = np.array(X,     dtype=np.float32)
    y_reg = np.array(y_reg, dtype=np.float32)
    # 3-class labels: 0=NEUTRAL, 1=UP, 2=DOWN
    y_cls = np.zeros(y_reg.shape, dtype=np.int32)
    for j, thresh in enumerate(cls_thresholds):
        y_cls[:, j] = np.where(y_reg[:, j] >  thresh, 1,
                      np.where(y_reg[:, j] < -thresh, 2, 0))
    return X, y_reg, y_cls


def time_based_split(X, y, train_ratio=0.8):
    """
    Split at a TEMPORAL boundary, not randomly.

    A random split leaks future data into training because sequences
    from the same stock at different time periods can end up on
    opposite sides of the boundary.
    """
    split = int(len(X) * train_ratio)
    return X[:split], X[split:], y[:split], y[split:]
