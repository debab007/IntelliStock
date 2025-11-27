import pandas as pd
import ta  # technical analysis library


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to the stock dataframe.
    df must contain: Open, High, Low, Close, Volume
    """

    df = df.copy()

    # Moving Averages
    df["MA_10"] = df["Close"].rolling(window=10).mean()
    df["MA_20"] = df["Close"].rolling(window=20).mean()

    # Exponential Moving Averages
    df["EMA_10"] = df["Close"].ewm(span=10, adjust=False).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()

    # RSI (Relative Strength Index)
    df["RSI"] = ta.momentum.RSIIndicator(close=df["Close"], window=14).rsi()

    # MACD
    macd = ta.trend.MACD(close=df["Close"])
    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_diff"] = macd.macd_diff()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close=df["Close"], window=20, window_dev=2)
    df["BB_high"] = bb.bollinger_hband()
    df["BB_low"] = bb.bollinger_lband()
    df["BB_mid"] = bb.bollinger_mavg()

    # Daily returns
    df["Returns"] = df["Close"].pct_change()

    # Volatility (rolling std)
    df["Volatility"] = df["Returns"].rolling(window=10).std()

    return df
