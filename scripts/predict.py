import os
from datetime import datetime, timedelta

import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf

from utils.indicators import add_technical_indicators

# --- Config ---
FEATURE_COLS = [
    "Open", "High", "Low", "Close", "Volume",
    "MA_10", "MA_20", "EMA_10", "EMA_20",
    "RSI", "MACD", "MACD_signal", "MACD_diff",
    "BB_high", "BB_low", "BB_mid", "Returns", "Volatility",
]

SCALER_PATH = os.path.join("data", "processed", "feature_scaler.pkl")
MODEL_PATH = os.path.join("models", "universal_lstm.keras")




def fetch_recent_data(ticker: str, lookback_days: int = 200) -> pd.DataFrame:
    """
    Download last `lookback_days` of OHLCV for given ticker and
    return a clean dataframe with columns: Date, Open, High, Low, Close, Volume
    """
    end = datetime.today()
    start = end - timedelta(days=lookback_days)

    df = yf.download(
        tickers=ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        group_by="column",
        auto_adjust=False,
    )

    # Handle MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index.name = "Date"
    return df


def prepare_model_input(df: pd.DataFrame, scaler, seq_length: int = 60):
    """
    Add indicators, scale features, and build the last sequence window.
    """
    df_ind = add_technical_indicators(df)
    df_ind = df_ind.dropna()

    if len(df_ind) < seq_length:
        raise ValueError(f"Not enough data to build a {seq_length}-day sequence.")

    # Keep only last `seq_length` rows
    df_last = df_ind.iloc[-seq_length:]

    features = df_last[FEATURE_COLS].values
    features_scaled = scaler.transform(features)  # (60, 18)

    # LSTM expects shape (1, 60, 18)
    X_input = np.expand_dims(features_scaled, axis=0)
    return X_input, df_ind


def predict_price(ticker: str):
    # 1) Load scaler & model
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError("Scaler not found. Run preprocess_data.py first.")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run train_model.py first.")

    scaler = joblib.load(SCALER_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)

    # 2) Fetch recent OHLCV
    print(f"\nFetching recent data for {ticker}...")
    df_ohlcv = fetch_recent_data(ticker)

    # 3) Prepare input window
    X_input, df_ind = prepare_model_input(df_ohlcv, scaler, seq_length=60)

    # 4) Predict next-day Close (in REAL RUPEES)
    pred_close = model.predict(X_input)[0, 0]
    last_close = df_ind["Close"].iloc[-1]

    print(f"\nLast available close price: {last_close:.2f}")
    print(f"Predicted next-day close:  {pred_close:.2f}")

    # 5) Plot last 60 days + predicted point
    last_60 = df_ind["Close"].iloc[-60:]
    dates = last_60.index

    plt.figure(figsize=(10, 5))
    plt.plot(dates, last_60.values, label="Last 60 days Close")

    next_day = dates[-1] + timedelta(days=1)
    plt.scatter(next_day, pred_close, color="red", label="Predicted Next Close")
    plt.title(f"{ticker} - Last 60 days & Next-Day Prediction")
    plt.xlabel("Date")
    plt.ylabel("Close Price (INR)")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    return pred_close


if __name__ == "__main__":
    # Quick manual test
    symbol = input("Enter NSE ticker (e.g., RELIANCE.NS): ").strip()
    predict_price(symbol)
