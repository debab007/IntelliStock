import numpy as np
import pandas as pd
import ta


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to a stock OHLCV dataframe.
    df must contain: Open, High, Low, Close, Volume
    """
    df = df.copy()

    # ── Trend / Moving Averages ───────────────────────────────────────────────
    # MA_10 removed (correlated with EMA_10 and MA_20)
    df["MA_20"]  = df["Close"].rolling(window=20).mean()
    df["EMA_10"] = df["Close"].ewm(span=10, adjust=False).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()

    # ── Momentum ──────────────────────────────────────────────────────────────
    df["RSI"] = ta.momentum.RSIIndicator(close=df["Close"], window=14).rsi()

    macd = ta.trend.MACD(close=df["Close"])
    df["MACD"]        = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_diff"]   = macd.macd_diff()

    stoch = ta.momentum.StochasticOscillator(
        high=df["High"], low=df["Low"], close=df["Close"],
        window=14, smooth_window=3
    )
    df["Stoch_K"] = stoch.stoch()
    df["Stoch_D"] = stoch.stoch_signal()

    df["Williams_R"] = ta.momentum.WilliamsRIndicator(
        high=df["High"], low=df["Low"], close=df["Close"], lbp=14
    ).williams_r()

    # ── Volatility / Bands ────────────────────────────────────────────────────
    # BB_high, BB_low, BB_mid removed (raw price levels subsumed by BB_pct + Close)
    bb = ta.volatility.BollingerBands(close=df["Close"], window=20, window_dev=2)
    df["BB_pct"]  = bb.bollinger_pband()

    df["ATR_14"] = ta.volatility.AverageTrueRange(
        high=df["High"], low=df["Low"], close=df["Close"], window=14
    ).average_true_range()

    # ── Trend Strength ────────────────────────────────────────────────────────
    df["ADX"] = ta.trend.ADXIndicator(
        high=df["High"], low=df["Low"], close=df["Close"], window=14
    ).adx()

    df["CCI"] = ta.trend.CCIIndicator(
        high=df["High"], low=df["Low"], close=df["Close"], window=20
    ).cci()

    # ── Volume ────────────────────────────────────────────────────────────────
    df["OBV"] = ta.volume.OnBalanceVolumeIndicator(
        close=df["Close"], volume=df["Volume"]
    ).on_balance_volume()

    vol_ma = df["Volume"].rolling(window=20).mean()
    df["Volume_MA_ratio"] = df["Volume"] / vol_ma.replace(0, float("nan"))

    # ── Returns & Realised Volatility ─────────────────────────────────────────
    df["Returns"]    = df["Close"].pct_change()
    df["Volatility"] = df["Returns"].rolling(window=10).std()

    # ── Volatility regime ─────────────────────────────────────────────────────
    vol_60d        = df["Returns"].rolling(window=60).std()
    df["Vol_10d"]  = df["Returns"].rolling(window=10).std()
    df["Vol_Ratio"] = df["Vol_10d"] / vol_60d.replace(0, np.nan)
    df["Vol_Spike"] = (df["Vol_Ratio"] > 2.0).astype(float)

    # Z-score: mean-reversion signal
    rolling_std_20   = df["Close"].rolling(window=20).std()
    df["Z_Score_20"] = (df["Close"] - df["MA_20"]) / rolling_std_20.replace(0, np.nan)

    df = _add_momentum_calendar_features(df)

    return df


def _add_momentum_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add momentum and calendar features."""
    df = df.copy()

    df["Ret_5d"]  = np.log(df["Close"] / df["Close"].shift(5))
    df["Ret_22d"] = np.log(df["Close"] / df["Close"].shift(22))

    df["Price_to_MA50"] = df["Close"] / df["EMA_50"]

    df["RSI_MA10"] = df["RSI"].ewm(span=10, adjust=False).mean()

    dow = df.index.dayofweek.astype(float)
    df["DOW_sin"] = np.sin(2 * np.pi * dow / 5.0)
    df["DOW_cos"] = np.cos(2 * np.pi * dow / 5.0)

    moy = df.index.month.astype(float)
    df["MOY_sin"] = np.sin(2 * np.pi * (moy - 1) / 12.0)
    df["MOY_cos"] = np.cos(2 * np.pi * (moy - 1) / 12.0)

    return df


def add_macro_sentiment_features(
    df: pd.DataFrame,
    india_vix_df: pd.DataFrame,
    usdinr_df: pd.DataFrame,
    crude_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge 5 macro/sentiment features into the stock dataframe:
      IndiaVIX_Level  — raw NSE fear index level
      IndiaVIX_Change — daily change in VIX
      IndiaVIX_ZScore — Z-score of VIX vs 20-day baseline
      USDINR_Return   — USD/INR daily return
      Crude_Return    — Brent Crude daily return
    """
    df = df.copy()

    vix = india_vix_df[["Close"]].copy().rename(columns={"Close": "IndiaVIX_Level"})
    vix["IndiaVIX_Change"] = vix["IndiaVIX_Level"].pct_change()
    vix_ma20  = vix["IndiaVIX_Level"].rolling(window=20).mean()
    vix_std20 = vix["IndiaVIX_Level"].rolling(window=20).std()
    vix["IndiaVIX_ZScore"] = (vix["IndiaVIX_Level"] - vix_ma20) / vix_std20.replace(0, np.nan)

    fx = usdinr_df[["Close"]].copy()
    fx["USDINR_Return"] = fx["Close"].pct_change()
    fx = fx[["USDINR_Return"]]

    oil = crude_df[["Close"]].copy()
    oil["Crude_Return"] = oil["Close"].pct_change()
    oil = oil[["Crude_Return"]]

    for source in [vix, fx, oil]:
        df = df.join(source, how="left")

    for col in ["IndiaVIX_Level", "IndiaVIX_Change", "IndiaVIX_ZScore",
                "USDINR_Return", "Crude_Return"]:
        df[col] = df[col].ffill()

    return df


def add_nifty_features(df: pd.DataFrame, nifty_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge Nifty 50 context features into the stock df:
      - Nifty_Return, Nifty_Volatility (market beta context)
      - Excess_Return (daily alpha vs broad market)
      - RS_5d, RS_22d (relative strength: stock excess return over 5/22 days vs Nifty)
    """
    df = df.copy()

    nifty = nifty_df[["Close"]].copy()
    nifty["Nifty_Return"]     = nifty["Close"].pct_change()
    nifty["Nifty_Volatility"] = nifty["Nifty_Return"].rolling(window=10).std()
    # Multi-day Nifty log-returns for relative strength computation
    nifty["Nifty_Ret5d"]  = np.log(nifty["Close"] / nifty["Close"].shift(5))
    nifty["Nifty_Ret22d"] = np.log(nifty["Close"] / nifty["Close"].shift(22))
    nifty = nifty[["Nifty_Return", "Nifty_Volatility", "Nifty_Ret5d", "Nifty_Ret22d"]]

    df = df.join(nifty, how="left")

    for col in ["Nifty_Return", "Nifty_Volatility", "Nifty_Ret5d", "Nifty_Ret22d"]:
        df[col] = df[col].ffill()

    df["Excess_Return"] = df["Returns"] - df["Nifty_Return"]

    # Relative strength: how much the stock outperformed Nifty over 5/22 days
    df["RS_5d"]  = df["Ret_5d"]  - df["Nifty_Ret5d"]
    df["RS_22d"] = df["Ret_22d"] - df["Nifty_Ret22d"]

    # Drop temporary Nifty multi-day columns (not in FEATURE_COLS)
    df.drop(columns=["Nifty_Ret5d", "Nifty_Ret22d"], inplace=True)

    return df
