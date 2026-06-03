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


# ── IntelliStock v5 feature configuration ─────────────────────────────────────

# Sentiment features (8) — new for v5
SENTIMENT_FEATURE_COLS = [
    "sent_finbert_mean",
    "sent_finbert_std",
    "sent_finbert_5d_ema",
    "sent_muril_mean",
    "sent_news_volume_z",
    "sent_gdelt_tone",
    "sent_missing_mask",
    "sent_fls_count",
]

# BSE corporate event features (8) — new for v5
BSE_EVENT_FEATURE_COLS = [
    "bse_result_announced",
    "bse_board_meeting",
    "bse_insider_trade",
    "bse_dividend_or_split",
    "bse_agm",
    "bse_event_count",
    "bse_days_to_result",
    "bse_days_since_result",
]

# FII/DII flow features (6) — new for v5
FII_DII_FEATURE_COLS = [
    "fii_net_flow",
    "dii_net_flow",
    "fii_net_flow_z20",
    "dii_net_flow_z20",
    "fii_dii_divergence",
    "inst_flow_5d_sum",
]

# Options features (5) — new for v5
OPTIONS_FEATURE_COLS = [
    "pcr_oi",
    "iv_skew",
    "max_pain",
    "pcr_5d_change",
    "options_available",
]

# Original 46 features — unchanged from v4
V4_FEATURE_COLS = [
    "Open", "High", "Low", "Close", "Volume",
    "MA_20", "EMA_10", "EMA_20", "EMA_50",
    "RSI", "MACD", "MACD_signal", "MACD_diff",
    "Stoch_K", "Stoch_D", "Williams_R",
    "BB_pct", "ATR_14",
    "Vol_10d", "Vol_Ratio", "Vol_Spike",
    "ADX", "CCI", "OBV", "Volume_MA_ratio",
    "Returns", "Volatility", "Ret_5d", "Ret_22d", "RS_5d", "RS_22d",
    "Nifty_Return", "Nifty_Volatility", "Price_to_MA50", "RSI_MA10",
    "DOW_sin", "DOW_cos", "MOY_sin", "MOY_cos",
    "Z_Score_20", "Excess_Return",
    "IndiaVIX_Level", "IndiaVIX_Change", "IndiaVIX_ZScore",
    "USDINR_Return", "Crude_Return",
]

# v5 total: 46 + 8 + 8 + 6 + 5 = 73 features
V5_FEATURE_COLS = (V4_FEATURE_COLS + SENTIMENT_FEATURE_COLS +
                   BSE_EVENT_FEATURE_COLS + FII_DII_FEATURE_COLS +
                   OPTIONS_FEATURE_COLS)

N_FEATURES_V5 = len(V5_FEATURE_COLS)  # should be 73

# Ticker name aliases for NER filtering
TICKER_NAMES = {
    "TCS":          ["Tata Consultancy Services", "TCS", "Tata Consultancy"],
    "INFY":         ["Infosys", "INFY", "Infosys Limited"],
    "HCLTECH":      ["HCL Technologies", "HCL Tech", "HCLTECH"],
    "WIPRO":        ["Wipro", "Wipro Limited"],
    "TECHM":        ["Tech Mahindra", "TechM"],
    "LTIM":         ["LTIMindtree", "LTI Mindtree", "LTIM"],
    "HDFCBANK":     ["HDFC Bank", "HDFC Banking", "HDFCBANK"],
    "ICICIBANK":    ["ICICI Bank", "ICICI Banking"],
    "KOTAKBANK":    ["Kotak Mahindra Bank", "Kotak Bank"],
    "BAJFINANCE":   ["Bajaj Finance", "Bajaj Financial"],
    "HINDUNILVR":   ["Hindustan Unilever", "HUL"],
    "ITC":          ["ITC Limited", "ITC Ltd"],
    "NESTLEIND":    ["Nestle India", "Nestlé India"],
    "BRITANNIA":    ["Britannia Industries", "Britannia"],
    "RELIANCE":     ["Reliance Industries", "Reliance", "RIL", "Mukesh Ambani"],
    "ONGC":         ["ONGC", "Oil and Natural Gas", "Oil & Natural Gas"],
    "GAIL":         ["GAIL India", "GAIL Limited"],
    "NTPC":         ["NTPC Limited", "NTPC", "National Thermal Power"],
    "BPCL":         ["Bharat Petroleum", "BPCL"],
    "IOC":          ["Indian Oil", "IOC", "Indian Oil Corporation"],
    "TATAMOTORS":   ["Tata Motors", "Tata Motor"],
    "MARUTI":       ["Maruti Suzuki", "Maruti"],
    "EICHERMOT":    ["Eicher Motors", "Royal Enfield"],
    "BAJAJ-AUTO":   ["Bajaj Auto", "Bajaj-Auto"],
    "TATASTEEL":    ["Tata Steel", "Tata Steel Limited"],
    "JSWSTEEL":     ["JSW Steel", "JSW"],
    "HINDALCO":     ["Hindalco", "Hindalco Industries"],
    "COALINDIA":    ["Coal India", "CIL"],
    "SUNPHARMA":    ["Sun Pharmaceutical", "Sun Pharma"],
    "CIPLA":        ["Cipla", "Cipla Limited"],
    "DRREDDY":      ["Dr Reddy", "Dr. Reddy's", "DRL"],
    "LUPIN":        ["Lupin Limited", "Lupin"],
    "BIOCON":       ["Biocon", "Biocon Limited"],
    "BHARTIARTL":   ["Bharti Airtel", "Airtel"],
    "IDEA":         ["Vodafone Idea", "Vi", "Idea Cellular"],
    "ULTRACEMCO":   ["UltraTech Cement", "Ultratech"],
    "GRASIM":       ["Grasim Industries", "Grasim"],
    "LT":           ["Larsen and Toubro", "L&T", "Larsen & Toubro"],
    "IRCTC":        ["IRCTC", "Indian Railway Catering"],
    "DMART":        ["Avenue Supermarts", "DMart", "D-Mart"],
    "BEL":          ["Bharat Electronics", "BEL"],
    "ADANIENT":     ["Adani Enterprises", "Adani Group"],
    "ADANIPORTS":   ["Adani Ports", "APSEZ"],
    "ADANIGREEN":   ["Adani Green Energy", "Adani Green"],
    "SBIN":         ["State Bank of India", "SBI"],
    "AXISBANK":     ["Axis Bank", "Axis Banking"],
    "INDUSINDBK":   ["IndusInd Bank", "IndusInd"],
    "YESBANK":      ["Yes Bank", "Yes Banking"],
    "IDFCFIRSTB":   ["IDFC First Bank", "IDFC"],
    "BANKBARODA":   ["Bank of Baroda", "BOB"],
    "PNB":          ["Punjab National Bank", "PNB"],
    "BAJAJFINSV":   ["Bajaj Finserv", "BFS"],
    "HDFC":         ["HDFC Limited", "HDFC"],
    "IDBI":         ["IDBI Bank", "IDBI"],
    "FEDERALBNK":   ["Federal Bank", "Federal Banking"],
    "DABUR":        ["Dabur India", "Dabur"],
    "MARICO":       ["Marico Limited", "Marico"],
    "COLPAL":       ["Colgate Palmolive", "Colgate"],
    "GODREJCP":     ["Godrej Consumer", "Godrej CP"],
    "UBL":          ["United Breweries", "Kingfisher"],
    "TATACONSUM":   ["Tata Consumer Products", "Tata Consumer"],
    "POWERGRID":    ["Power Grid Corporation", "PowerGrid"],
    "HPCL":         ["Hindustan Petroleum", "HPCL"],
    "TATAPOWER":    ["Tata Power", "Tata Power Company"],
    "HEROMOTOCO":   ["Hero MotoCorp", "Hero Honda"],
    "TVSMOTOR":     ["TVS Motor", "TVS"],
    "ASHOKLEY":     ["Ashok Leyland", "AL"],
    "M&M":          ["Mahindra and Mahindra", "M&M", "Mahindra"],
    "BHARATFORG":   ["Bharat Forge", "BF"],
    "SAIL":         ["Steel Authority of India", "SAIL"],
    "NMDC":         ["NMDC Limited", "NMDC"],
    "VEDL":         ["Vedanta Limited", "Vedanta"],
    "JINDALSTEL":   ["Jindal Steel", "JSP"],
    "NATIONALUM":   ["National Aluminium", "NALCO"],
    "DIVISLAB":     ["Divi's Laboratories", "Divi"],
    "AUROPHARMA":   ["Aurobindo Pharma", "Aurobindo"],
    "GLENMARK":     ["Glenmark Pharmaceuticals", "Glenmark"],
    "ABBOTINDIA":   ["Abbott India", "Abbott"],
    "ZYDUSLIFE":    ["Zydus Lifesciences", "Zydus"],
    "TATACOMM":     ["Tata Communications", "Tata Comm"],
    "NETWORK18":    ["Network18", "Network 18"],
    "DISHTV":       ["Dish TV", "DishTV"],
    "SHREECEM":     ["Shree Cement", "Shree"],
    "AMBUJACEM":    ["Ambuja Cements", "Ambuja"],
    "ACC":          ["ACC Limited", "ACC Cement"],
    "MPHASIS":      ["Mphasis Limited", "Mphasis"],
    "COFORGE":      ["Coforge Limited", "Coforge"],
    "PERSISTENT":   ["Persistent Systems", "Persistent"],
}

# BSE scrip codes (look up missing ones at bseindia.com)
BSE_SCRIP_CODES = {
    "TCS": "532540", "INFY": "500209", "HCLTECH": "532281",
    "WIPRO": "507685", "RELIANCE": "500325", "HDFCBANK": "500180",
    "ICICIBANK": "532174", "KOTAKBANK": "500247", "BAJFINANCE": "500034",
    "HINDUNILVR": "500696", "ITC": "500875", "NESTLEIND": "500790",
    "TATAMOTORS": "500570", "MARUTI": "532500", "TATASTEEL": "500470",
    "JSWSTEEL": "500228", "HINDALCO": "500440", "SUNPHARMA": "524715",
    "CIPLA": "500087", "DRREDDY": "500124", "LUPIN": "500257",
    "BHARTIARTL": "532454", "ULTRACEMCO": "532538", "LT": "500510",
    "ADANIENT": "512599", "ADANIPORTS": "532921", "NTPC": "532555",
    "ONGC": "500312", "BPCL": "500547", "COALINDIA": "533278",
    "SBIN": "500112", "AXISBANK": "532215", "INDUSINDBK": "532187",
    "BAJAJFINSV": "532978", "POWERGRID": "532898", "TATAPOWER": "500400",
    "HEROMOTOCO": "500182", "TATASTEEL": "500470", "EICHERMOT": "505200",
}


def set_all_seeds(seed: int = 42) -> None:
    """Set all random seeds for reproducibility (Python, NumPy, PyTorch)."""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
