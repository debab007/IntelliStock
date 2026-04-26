"""
Central configuration for IntelliStock.

All scripts import constants from here so there is a single source of
truth for the feature list, sequence length, and model dimensions.
Changing a value here propagates automatically to every script that
uses it — no manual search-and-replace needed.
"""

FEATURE_COLS = [
    # Raw OHLCV
    "Open", "High", "Low", "Close", "Volume",

    # Moving averages — medium and long trend (MA_10 removed: correlated with EMA_10/MA_20)
    "MA_20", "EMA_10", "EMA_20", "EMA_50",

    # Momentum indicators
    "RSI",          # Relative Strength Index (0–100)
    "MACD",         # EMA(12) − EMA(26)
    "MACD_signal",  # 9-day EMA of MACD
    "MACD_diff",    # MACD histogram
    "Stoch_K",      # Stochastic %K (0–100) — fast momentum
    "Stoch_D",      # Stochastic %D — smoothed signal line
    "Williams_R",   # Williams %R (−100–0) — overbought/oversold

    # Volatility — BB_high/BB_low/BB_mid removed (raw price levels, subsumed by BB_pct+Close)
    "BB_pct",    # %B: price position within the bands (0=low end, 1=high end)
    "ATR_14",    # Average True Range — true volatility including gaps

    # Volatility regime features
    "Vol_10d",   # 10-day rolling std of returns
    "Vol_Ratio", # Vol_10d / Vol_60d — short vs long-term vol regime
    "Vol_Spike", # 1 when Vol_Ratio > 2.0 (volatility breakout signal)

    # Trend strength
    "ADX",  # Average Directional Index — how strong the trend is (0–100)
    "CCI",  # Commodity Channel Index — deviation from average price

    # Volume
    "OBV",            # On Balance Volume — cumulative volume flow
    "Volume_MA_ratio", # Current volume / 20-day avg volume — activity spikes

    # Returns and realised volatility
    "Returns",    # Daily % change
    "Volatility", # 10-day rolling std of Returns

    # Market-wide context
    "Nifty_Return",     # Nifty 50 daily return — broad market direction
    "Nifty_Volatility", # 10-day rolling std of Nifty returns — market risk regime

    # Multi-day momentum factors (Jegadeesh-Titman)
    "Ret_5d",           # 5-day cumulative log-return
    "Ret_22d",          # 22-day cumulative log-return

    # Relative strength vs Nifty (alpha signals)
    "RS_5d",            # 5-day excess return: stock Ret_5d minus Nifty Ret_5d
    "RS_22d",           # 22-day excess return: stock Ret_22d minus Nifty Ret_22d

    # Scale-invariant trend position
    "Price_to_MA50",    # Close / EMA_50

    # Smoothed momentum
    "RSI_MA10",         # 10-day EMA of RSI

    # Cyclical calendar features (sin/cos preserve circular order)
    "DOW_sin", "DOW_cos",   # day-of-week cycle
    "MOY_sin", "MOY_cos",   # month-of-year cycle

    # Mean-reversion and alpha signals
    "Z_Score_20",     # (Close - MA_20) / rolling_std_20
    "Excess_Return",  # stock daily return minus Nifty return

    # Macro / sentiment features
    "IndiaVIX_Level",   # NSE fear index level — high = fear/sell-off regime
    "IndiaVIX_Change",  # daily change in VIX — rising = increasing fear
    "IndiaVIX_ZScore",  # Z-score of VIX vs 20-day baseline — extreme fear signal
    "USDINR_Return",    # USD/INR daily return — positive = rupee weakening
    "Crude_Return",     # Brent Crude daily return — oil price macro signal
]

# Lookback window: 60 trading days (~3 calendar months)
SEQ_LENGTH = 60

# Derived — do not edit directly
N_FEATURES = len(FEATURE_COLS)  # 46

# Forecast horizons in trading days: next week, next month
PREDICTION_HORIZONS = [5, 22]
N_HORIZONS = len(PREDICTION_HORIZONS)  # 2

# Holdout test set: sequences whose end date falls on or after this date
TEST_CUTOFF_DATE = "2024-10-01"

# Number of ensemble models to train (different random seeds)
N_ENSEMBLE_MODELS = 5

# Sector mapping: ticker prefix → sector label
SECTOR_MAP = {
    "TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "WIPRO": "IT", "TECHM": "IT",
    "LTIM": "IT", "MPHASIS": "IT", "COFORGE": "IT", "PERSISTENT": "IT",
    "HDFCBANK": "Banking", "ICICIBANK": "Banking", "KOTAKBANK": "Banking",
    "AXISBANK": "Banking", "SBIN": "Banking", "INDUSINDBK": "Banking",
    "YESBANK": "Banking", "IDFCFIRSTB": "Banking", "BANKBARODA": "Banking",
    "PNB": "Banking", "BAJFINANCE": "Banking", "BAJAJFINSV": "Banking",
    "HDFC": "Banking", "IDBI": "Banking", "FEDERALBNK": "Banking",
    "HINDUNILVR": "FMCG", "ITC": "FMCG", "NESTLEIND": "FMCG", "DABUR": "FMCG",
    "MARICO": "FMCG", "BRITANNIA": "FMCG", "COLPAL": "FMCG", "GODREJCP": "FMCG",
    "UBL": "FMCG", "TATACONSUM": "FMCG",
    "RELIANCE": "Energy", "ONGC": "Energy", "GAIL": "Energy", "NTPC": "Energy",
    "POWERGRID": "Energy", "BPCL": "Energy", "HPCL": "Energy",
    "TATAPOWER": "Energy", "IOC": "Energy", "ADANIGREEN": "Energy",
    "TATAMOTORS": "Auto", "MARUTI": "Auto", "EICHERMOT": "Auto",
    "HEROMOTOCO": "Auto", "BAJAJ-AUTO": "Auto", "TVSMOTOR": "Auto",
    "ASHOKLEY": "Auto", "M&M": "Auto", "BHARATFORG": "Auto", "AMARAJABAT": "Auto",
    "TATASTEEL": "Metals", "JSWSTEEL": "Metals", "HINDALCO": "Metals",
    "SAIL": "Metals", "NMDC": "Metals", "VEDL": "Metals", "COALINDIA": "Metals",
    "JINDALSTEL": "Metals", "NATIONALUM": "Metals", "ADANIENT": "Metals",
    "SUNPHARMA": "Pharma", "CIPLA": "Pharma", "DRREDDY": "Pharma",
    "DIVISLAB": "Pharma", "AUROPHARMA": "Pharma", "BIOCON": "Pharma",
    "LUPIN": "Pharma", "GLENMARK": "Pharma", "ABBOTINDIA": "Pharma",
    "ZYDUSLIFE": "Pharma",
    "BHARTIARTL": "Telecom", "IDEA": "Telecom", "TATACOMM": "Telecom",
    "NETWORK18": "Telecom", "DISHTV": "Telecom",
    "ULTRACEMCO": "Infra_Cement", "GRASIM": "Infra_Cement",
    "SHREECEM": "Infra_Cement", "AMBUJACEM": "Infra_Cement",
    "ACC": "Infra_Cement", "ADANIPORTS": "Infra_Cement",
    "LT": "Infra_Cement", "IRCTC": "Infra_Cement",
    "DMART": "Infra_Cement", "BEL": "Infra_Cement",
}


def ticker_to_sector(ticker_or_filename: str) -> str:
    """Map a ticker symbol or indicator filename to its sector label."""
    base = (ticker_or_filename
            .replace(".NS", "").replace(".csv", "")
            .replace("_NS", "").replace("_", "").upper())
    for key, sector in SECTOR_MAP.items():
        if base.startswith(key.upper().replace("-", "").replace("&", "")):
            return sector
    return "Other"


# ── Sentiment pipeline ────────────────────────────────────────────────────────

import os as _os

SENTIMENT_CACHE_DIR    = _os.path.join("data", "sentiment")
SENTIMENT_FUSION_ALPHA = 0.75   # model weight; sentiment gets (1 - alpha) = 0.25

COMPANY_NAME_MAP = {
    "RELIANCE":   "Reliance Industries",
    "TCS":        "Tata Consultancy Services",
    "HDFCBANK":   "HDFC Bank",
    "ICICIBANK":  "ICICI Bank",
    "INFY":       "Infosys",
    "HCLTECH":    "HCL Technologies",
    "WIPRO":      "Wipro",
    "SBIN":       "State Bank of India",
    "KOTAKBANK":  "Kotak Mahindra Bank",
    "AXISBANK":   "Axis Bank",
    "TATAMOTORS": "Tata Motors",
    "MARUTI":     "Maruti Suzuki",
    "BAJFINANCE": "Bajaj Finance",
    "BAJAJFINSV": "Bajaj Finserv",
    "SUNPHARMA":  "Sun Pharmaceutical",
    "BHARTIARTL": "Bharti Airtel",
    "NTPC":       "NTPC Limited",
    "POWERGRID":  "Power Grid Corporation",
    "ULTRACEMCO": "UltraTech Cement",
    "TATASTEEL":  "Tata Steel",
    "HINDALCO":   "Hindalco Industries",
    "ONGC":       "Oil and Natural Gas Corporation",
    "GAIL":       "GAIL India",
    "BPCL":       "Bharat Petroleum",
    "HPCL":       "Hindustan Petroleum",
    "IOC":        "Indian Oil Corporation",
    "ADANIGREEN": "Adani Green Energy",
    "ADANIPORTS": "Adani Ports",
    "ADANIENT":   "Adani Enterprises",
    "HINDUNILVR": "Hindustan Unilever",
    "ITC":        "ITC Limited",
    "NESTLEIND":  "Nestle India",
    "DABUR":      "Dabur India",
    "BRITANNIA":  "Britannia Industries",
    "DIVISLAB":   "Divi's Laboratories",
    "DRREDDY":    "Dr Reddy's Laboratories",
    "CIPLA":      "Cipla",
    "LUPIN":      "Lupin",
    "EICHERMOT":  "Eicher Motors",
    "HEROMOTOCO": "Hero MotoCorp",
    "JSWSTEEL":   "JSW Steel",
    "COALINDIA":  "Coal India",
    "IRCTC":      "IRCTC",
    "DMART":      "Avenue Supermarts",
    "LT":         "Larsen and Toubro",
    "IDEA":       "Vodafone Idea",
}


def ticker_to_company(ticker: str) -> str:
    """Return a human-readable company name for use in news search queries."""
    base = (ticker
            .replace(".NS", "").replace(".BO", "")
            .replace("-", "").replace("_", "").upper())
    for key, name in COMPANY_NAME_MAP.items():
        if base.startswith(key.upper().replace("-", "").replace("&", "")):
            return name
    return base   # fallback: use the stripped ticker itself
