"""
Step 2 — Compute technical indicators for all downloaded stocks.

Reads each raw OHLCV CSV from data/raw/, adds 15 engineered features
(moving averages, RSI, MACD, Bollinger Bands, returns, volatility) via
utils/indicators.py, then merges two Nifty 50 market-context features
(Nifty_Return, Nifty_Volatility).  The resulting 20-column DataFrames
are saved to data/indicators/.

Empty files (delisted stocks) are skipped with a warning.

Run: python scripts/generate_indicators.py
"""

import sys
import os
import logging

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import pandas as pd
from utils.indicators import add_technical_indicators, add_nifty_features, add_macro_sentiment_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RAW_DIR = "data/raw"
OUT_DIR = "data/indicators"
os.makedirs(OUT_DIR, exist_ok=True)

# Load Nifty 50 once — broad market benchmark
nifty_path = os.path.join(RAW_DIR, "NSEI.csv")
if not os.path.exists(nifty_path):
    raise FileNotFoundError("NSEI.csv not found in data/raw/. Run collect_data.py first.")
nifty_df = pd.read_csv(nifty_path, parse_dates=True, index_col=0)
nifty_df.index.name = "Date"
logger.info(f"Loaded Nifty 50: {len(nifty_df)} rows")

# Load macro/sentiment data — India VIX, USD/INR, Brent Crude
def _load_macro(filename: str, label: str) -> pd.DataFrame:
    path = os.path.join(RAW_DIR, filename)
    if not os.path.exists(path):
        logger.warning(f"  {label} ({filename}) not found — run collect_data.py to download it.")
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=True, index_col=0)
    df.index.name = "Date"
    logger.info(f"Loaded {label}: {len(df)} rows")
    return df

india_vix_df = _load_macro("INDIAVIX.csv",  "India VIX")
usdinr_df    = _load_macro("USDINR_X.csv",  "USD/INR")
crude_df     = _load_macro("BZ_F.csv",       "Brent Crude")

_macro_available = not india_vix_df.empty and not usdinr_df.empty and not crude_df.empty
if not _macro_available:
    logger.warning("One or more macro files missing — macro features will be SKIPPED.")

# Process every stock CSV (skip the index file itself)
files = [f for f in os.listdir(RAW_DIR) if f.endswith(".csv") and f != "NSEI.csv"]
logger.info(f"Processing {len(files)} stock files...")

skipped = 0
for file in files:
    path = os.path.join(RAW_DIR, file)
    df = pd.read_csv(path, parse_dates=True, index_col=0)
    df.index.name = "Date"

    if df.empty:
        logger.warning(f"  SKIPPED {file} — empty file (stock possibly delisted)")
        skipped += 1
        continue

    logger.info(f"  {file}")
    df = add_technical_indicators(df)
    df = add_nifty_features(df, nifty_df)
    if _macro_available:
        df = add_macro_sentiment_features(df, india_vix_df, usdinr_df, crude_df)
    df = df.dropna()

    out_path = os.path.join(OUT_DIR, file)
    df.to_csv(out_path)

if skipped:
    logger.warning(f"Skipped {skipped} empty file(s) — remove delisted tickers from collect_data.py to avoid re-downloading them.")

logger.info(f"Done — indicator files saved to {OUT_DIR}/")
