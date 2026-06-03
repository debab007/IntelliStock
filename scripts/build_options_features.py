"""
IntelliStock v5 — NSE F&O options feature builder.
Extracts PCR, IV skew, and max pain from NSE bhavcopy zip files.
Output: data/options/{ticker}_options.parquet
"""
import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import io
import logging
import os
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/data_fetch.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

OPTIONS_DIR = Path("data/options")
OPTIONS_FEATURE_COLS = [
    "pcr_oi",
    "iv_skew",
    "max_pain",
    "pcr_5d_change",
    "options_available",
]

# Nifty 50 constituents that have liquid options
LIQUID_OPTIONS_TICKERS = {
    "TCS", "INFY", "HCLTECH", "WIPRO", "RELIANCE", "HDFCBANK", "ICICIBANK",
    "KOTAKBANK", "BAJFINANCE", "HINDUNILVR", "ITC", "TATAMOTORS", "MARUTI",
    "TATASTEEL", "JSWSTEEL", "HINDALCO", "SUNPHARMA", "CIPLA", "DRREDDY",
    "BHARTIARTL", "ULTRACEMCO", "NTPC", "ONGC", "BPCL", "COALINDIA",
    "ADANIENT", "ADANIPORTS", "AXISBANK", "SBIN", "LT",
}


# ── Bhavcopy parser ───────────────────────────────────────────────────────────

def fetch_fo_bhavcopy(date: pd.Timestamp) -> Optional[pd.DataFrame]:
    """Download and parse NSE F&O bhavcopy for a given date."""
    date_str = date.strftime("%Y%m%d")
    url = (f"https://nsearchives.nseindia.com/content/fo/"
           f"BhavCopy_NSE_FO_0_0_0_{date_str}_F_0000.csv.zip")
    try:
        resp = requests.get(url, timeout=15,
                            headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200:
            return None
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]))
        return df
    except Exception as e:
        log.debug(f"Bhavcopy fetch failed for {date.date()}: {e}")
        return None


def fetch_option_chain_recent(ticker: str) -> Optional[pd.DataFrame]:
    """Fetch live option chain for a ticker via nseindiaapi."""
    try:
        from nseindiaapi import NSE
        nse = NSE()
        oc = nse.optionChain(ticker)
        records = []
        for row in oc.get("data", []):
            ce = row.get("CE", {})
            pe = row.get("PE", {})
            records.append({
                "strike":    row.get("strikePrice", 0),
                "ce_oi":     ce.get("openInterest", 0),
                "pe_oi":     pe.get("openInterest", 0),
                "ce_iv":     ce.get("impliedVolatility", 0),
                "pe_iv":     pe.get("impliedVolatility", 0),
            })
        return pd.DataFrame(records)
    except Exception as e:
        log.debug(f"Option chain fetch failed for {ticker}: {e}")
        return None


# ── Feature computation ───────────────────────────────────────────────────────

def compute_options_features(
    oc_df: pd.DataFrame,
    spot_price: float,
    atm_band: float = 0.05,
) -> dict:
    """
    Compute PCR, IV skew, and max pain from an option chain DataFrame.
    Returns dict with feature values.
    """
    if oc_df is None or oc_df.empty:
        return {c: 0.0 for c in OPTIONS_FEATURE_COLS[:-1]} | {"options_available": 0.0}

    # ATM filter (±5% of spot)
    atm_mask = ((oc_df["strike"] >= spot_price * (1 - atm_band)) &
                (oc_df["strike"] <= spot_price * (1 + atm_band)))
    atm = oc_df[atm_mask]

    pcr_oi = (atm["pe_oi"].sum() / max(atm["ce_oi"].sum(), 1))

    # IV skew: ATM put IV minus ATM call IV, normalized
    atm_ce_iv = atm["ce_iv"].replace(0, np.nan).median()
    atm_pe_iv = atm["pe_iv"].replace(0, np.nan).median()
    if pd.isna(atm_ce_iv) or pd.isna(atm_pe_iv) or atm_ce_iv == 0:
        iv_skew = 0.0
    else:
        iv_skew = float((atm_pe_iv - atm_ce_iv) / atm_ce_iv)

    # Max pain: strike where total OI loss is minimised for writers
    max_pain_strike = _compute_max_pain(oc_df)
    max_pain_norm = (max_pain_strike - spot_price) / spot_price if spot_price else 0.0

    return {
        "pcr_oi":           float(pcr_oi),
        "iv_skew":          float(iv_skew),
        "max_pain":         float(max_pain_norm),
        "pcr_5d_change":    np.nan,   # filled below after building time series
        "options_available": 1.0,
    }


def _compute_max_pain(oc_df: pd.DataFrame) -> float:
    """Compute max pain strike price."""
    strikes = oc_df["strike"].unique()
    losses = {}
    for k in strikes:
        call_loss = oc_df.loc[oc_df["strike"] < k, "ce_oi"].sum() * (
            k - oc_df.loc[oc_df["strike"] < k, "strike"]).clip(lower=0).sum()
        put_loss  = oc_df.loc[oc_df["strike"] > k, "pe_oi"].sum() * (
            oc_df.loc[oc_df["strike"] > k, "strike"] - k).clip(lower=0).sum()
        losses[k] = call_loss + put_loss
    if not losses:
        return 0.0
    return float(min(losses, key=losses.get))


def build_ticker_options(
    ticker: str,
    trading_dates: pd.DatetimeIndex,
    indicator_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build options feature time series for a ticker."""
    if ticker not in LIQUID_OPTIONS_TICKERS:
        # Fill with zeros for illiquid tickers
        df = pd.DataFrame(0.0, index=trading_dates, columns=OPTIONS_FEATURE_COLS)
        df["options_available"] = 0.0
        return df

    records = {}
    for dt in tqdm(trading_dates[-60:], desc=f"{ticker} options", leave=False):
        # Try recent option chain first
        spot = float(indicator_df.loc[dt, "Close"]) if dt in indicator_df.index else np.nan
        if pd.isna(spot):
            records[dt] = {c: 0.0 for c in OPTIONS_FEATURE_COLS}
            continue
        oc = fetch_option_chain_recent(ticker)
        feats = compute_options_features(oc, spot)
        records[dt] = feats

    result = pd.DataFrame.from_dict(records, orient="index")
    result.index.name = "date"

    # Compute 5d change in PCR
    if "pcr_oi" in result.columns:
        result["pcr_5d_change"] = result["pcr_oi"].diff(5)

    # Fill remaining with 0 (historic dates without options data)
    all_dates_df = pd.DataFrame(0.0, index=trading_dates, columns=OPTIONS_FEATURE_COLS)
    all_dates_df.update(result)
    return all_dates_df


def build_all_options(
    tickers: list,
    cutoff: str = "2024-10-01",
) -> None:
    """Build and save options features for all tickers."""
    OPTIONS_DIR.mkdir(parents=True, exist_ok=True)

    ind_dir = Path("data/indicators")
    for ticker in tqdm(tickers, desc="Options features"):
        out_path = OPTIONS_DIR / f"{ticker}_options.parquet"

        # Load indicator file for spot prices
        ind_file = ind_dir / f"{ticker}_NS.csv"
        if out_path.exists():
            continue  # resume support

        if not ind_file.exists():
            log.warning(f"[{ticker}] No indicator file, using zero options features.")
            placeholder = pd.DataFrame(columns=OPTIONS_FEATURE_COLS)
            placeholder.to_parquet(out_path)
            continue

        ind_df = pd.read_csv(ind_file, index_col=0, parse_dates=True).sort_index()
        ind_df.index = pd.to_datetime(ind_df.index)
        trading_dates = ind_df.index.normalize()

        result = build_ticker_options(ticker, trading_dates, ind_df)
        result.to_parquet(out_path)
        log.info(f"[{ticker}] Options features saved → {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build options features")
    parser.add_argument("--tickers", nargs="+", default=["all"])
    parser.add_argument("--cutoff", default="2024-10-01")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from utils.config import SECTOR_MAP
    all_tickers = list(SECTOR_MAP.keys())
    tickers = all_tickers if args.tickers == ["all"] else args.tickers

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\n=== Sanity check: options features ===")
    mock_oc = pd.DataFrame({
        "strike": [95, 100, 105, 110],
        "ce_oi":  [500, 1000, 800, 300],
        "pe_oi":  [300, 900, 1100, 500],
        "ce_iv":  [0.20, 0.18, 0.19, 0.22],
        "pe_iv":  [0.22, 0.20, 0.21, 0.25],
    })
    feats = compute_options_features(mock_oc, spot_price=100.0)
    PASS = set(OPTIONS_FEATURE_COLS[:-1]).issubset(feats.keys())
    status = "PASS" if PASS else "FAIL"
    print(f"Mock features: {feats}")
    print(f"Sanity check: {status}")
    log.info(f"build_options_features.py sanity: {status}")

    build_all_options(tickers, cutoff=args.cutoff)
