"""
Step 1 — Download historical OHLCV data for 90 NSE stocks and the Nifty 50 index.

Uses yfinance to pull daily data from 2015-01-01 to today and saves each
ticker as a CSV in data/raw/.  Skips any ticker that returns an empty
DataFrame (delisted or bad symbol) and logs a warning instead of crashing.

Run: python scripts/collect_data.py
"""

import os
import logging
from datetime import datetime
import yfinance as yf
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

TICKERS = [
    # IT & Technology (10)
    "TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS",
    "LTIM.NS", "MPHASIS.NS", "COFORGE.NS", "PERSISTENT.NS", "LTI.NS",

    # Banking & Finance (15)
    "HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS",
    "INDUSINDBK.NS", "YESBANK.NS", "IDFCFIRSTB.NS", "BANKBARODA.NS", "PNB.NS",
    "BAJFINANCE.NS", "BAJAJFINSV.NS", "HDFC.NS", "IDBI.NS", "FEDERALBNK.NS",

    # FMCG (10)
    "HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "DABUR.NS", "MARICO.NS",
    "BRITANNIA.NS", "COLPAL.NS", "GODREJCP.NS", "UBL.NS", "TATACONSUM.NS",

    # Energy & Power (10)
    "RELIANCE.NS", "ONGC.NS", "GAIL.NS", "NTPC.NS", "POWERGRID.NS",
    "BPCL.NS", "HPCL.NS", "TATAPOWER.NS", "IOC.NS", "ADANIGREEN.NS",

    # Automobiles (10)
    "TATAMOTORS.NS", "MARUTI.NS", "EICHERMOT.NS", "HEROMOTOCO.NS", "BAJAJ-AUTO.NS",
    "TVSMOTOR.NS", "ASHOKLEY.NS", "M&M.NS", "BHARATFORG.NS", "AMARAJABAT.NS",

    # Metals & Mining (10)
    "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "SAIL.NS", "NMDC.NS",
    "VEDL.NS", "COALINDIA.NS", "JINDALSTEL.NS", "NATIONALUM.NS", "ADANIENT.NS",

    # Pharma & Healthcare (10)
    "SUNPHARMA.NS", "CIPLA.NS", "DRREDDY.NS", "DIVISLAB.NS", "AUROPHARMA.NS",
    "BIOCON.NS", "LUPIN.NS", "GLENMARK.NS", "ABBOTINDIA.NS", "ZYDUSLIFE.NS",

    # Telecom & Media (5)
    "BHARTIARTL.NS", "IDEA.NS", "TATACOMM.NS", "NETWORK18.NS", "DISHTV.NS",

    # Construction, Infra & Cement (10)
    "ULTRACEMCO.NS", "GRASIM.NS", "SHREECEM.NS", "AMBUJACEM.NS", "ACC.NS",
    "ADANIPORTS.NS", "L&T.NS", "IRCTC.NS", "DMART.NS", "BEL.NS",
]

# Market indices and macro data — downloaded as global features for all stocks
INDICES = [
    "^NSEI",       # Nifty 50 — broad market benchmark
    "^INDIAVIX",   # India VIX — NSE fear/sentiment index
    "USDINR=X",    # USD/INR exchange rate — rupee strength
    "BZ=F",        # Brent Crude — oil price (India is a major importer)
]

START_DATE = "2015-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")
DATA_DIR = "data/raw"
os.makedirs(DATA_DIR, exist_ok=True)


def download_and_save(ticker: str) -> None:
    """
    Download OHLCV history for one ticker and save it to data/raw/.

    Skips silently (with a warning) if yfinance returns an empty DataFrame
    or raises an exception — a single network failure or delisted symbol
    will not abort the entire batch download.
    """
    logger.info(f"Downloading {ticker} ...")
    try:
        df = yf.download(
            tickers=ticker,
            start=START_DATE,
            end=END_DATE,
            group_by="column",
            auto_adjust=False,
        )
    except Exception as exc:
        logger.warning(f"  FAILED {ticker} — {exc}")
        return

    if df.empty:
        logger.warning(f"  SKIPPED {ticker} — empty response (possibly delisted)")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna()
    df.index.name = "Date"

    available = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[available]

    # Safe filename: strip special chars (e.g. ^INDIAVIX → INDIAVIX, USDINR=X → USDINR_X)
    safe_name = ticker.replace("^", "").replace(".", "_").replace("=", "_")
    filepath = os.path.join(DATA_DIR, safe_name + ".csv")

    if os.path.exists(filepath):
        os.remove(filepath)

    df.to_csv(filepath)
    logger.info(f"Saved {len(df)} rows → {filepath}")


for ticker in TICKERS:
    download_and_save(ticker)

for index in INDICES:
    download_and_save(index)

logger.info("All downloads complete.")
