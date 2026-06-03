"""
IntelliStock v5 — BSE corporate announcement feature builder.
Fetches BSE corporate events and encodes them as 8 daily binary/count features.
Output: data/bse_announcements/{ticker}_announcements.parquet
        data/features/{ticker}_bse_events.parquet
"""
import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import logging
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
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

BSE_ANN_DIR  = Path("data/bse_announcements")
FEATURES_DIR = Path("data/features")

BSE_CATEGORY_MAP = {
    "RESULT":       "bse_result_announced",
    "BOARD_MEETING":"bse_board_meeting",
    "INSIDER":      "bse_insider_trade",
    "DIVIDEND":     "bse_dividend_or_split",
    "BONUS":        "bse_dividend_or_split",
    "SPLIT":        "bse_dividend_or_split",
    "AGM":          "bse_agm",
}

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


# ── BSE data fetcher ──────────────────────────────────────────────────────────

def fetch_bse_announcements(
    ticker: str,
    scrip_code: str,
    from_date: str = "2014-01-01",
    to_date: str   = "2024-12-31",
) -> Optional[pd.DataFrame]:
    """Fetch BSE corporate announcements for a given scrip code."""
    try:
        from bseindiaapi import BSE
        bse = BSE()
        data = bse.announcements(
            scripcode=scrip_code,
            from_date=from_date,
            to_date=to_date,
        )
        if not data:
            return None
        df = pd.DataFrame(data)
        return df
    except Exception as e:
        log.warning(f"[{ticker}] BSE fetch failed: {e}")
        return None


# ── Feature encoder ───────────────────────────────────────────────────────────

def encode_bse_events(
    df_ann: Optional[pd.DataFrame],
    trading_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Encode BSE announcements as 8 daily features on trading_dates index.
    Returns DataFrame with BSE_EVENT_FEATURE_COLS as columns.
    """
    result = pd.DataFrame(0.0, index=trading_dates, columns=BSE_EVENT_FEATURE_COLS)
    result.index.name = "date"

    if df_ann is None or df_ann.empty:
        result["bse_days_to_result"]   = 999.0
        result["bse_days_since_result"] = 999.0
        return result

    # Normalise date column
    date_col = None
    for col in ("DissemDT", "ANNOUNCED_DATE", "date", "Date", "AnnouncedDate"):
        if col in df_ann.columns:
            date_col = col
            break
    if date_col is None:
        log.debug("BSE announcements: no recognisable date column.")
        return result

    df_ann = df_ann.copy()
    df_ann["ann_date"] = pd.to_datetime(df_ann[date_col], errors="coerce").dt.normalize()
    df_ann = df_ann.dropna(subset=["ann_date"])

    # Category column detection
    cat_col = None
    for col in ("CATEGORYNAME", "Category", "SubCatName", "category"):
        if col in df_ann.columns:
            cat_col = col
            break

    result_dates = []

    for ann_date, group in df_ann.groupby("ann_date"):
        if ann_date not in trading_dates:
            continue
        result.loc[ann_date, "bse_event_count"] = np.log1p(len(group))

        if cat_col:
            for _, row in group.iterrows():
                cat = str(row[cat_col]).upper()
                for kw, feat in BSE_CATEGORY_MAP.items():
                    if kw in cat:
                        result.loc[ann_date, feat] = 1.0
                        if feat == "bse_result_announced":
                            result_dates.append(ann_date)

    # Compute days_to_result and days_since_result
    result_dates_sorted = sorted(set(result_dates))
    for i, dt in enumerate(trading_dates):
        future_results = [r for r in result_dates_sorted if r > dt]
        past_results   = [r for r in result_dates_sorted if r <= dt]
        result.loc[dt, "bse_days_to_result"] = (
            (future_results[0] - dt).days if future_results else 999.0
        )
        result.loc[dt, "bse_days_since_result"] = (
            (dt - past_results[-1]).days if past_results else 999.0
        )

    return result


def build_all_bse(
    tickers: list,
    from_date: str = "2014-01-01",
    to_date: str   = "2024-12-31",
    throttle: bool = False,
) -> None:
    """Build and save BSE event features for all tickers."""
    BSE_ANN_DIR.mkdir(parents=True, exist_ok=True)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    from utils.config import BSE_SCRIP_CODES
    ind_dir = Path("data/indicators")

    for ticker in tqdm(tickers, desc="BSE events"):
        scrip_code = BSE_SCRIP_CODES.get(ticker)
        out_ann  = BSE_ANN_DIR  / f"{ticker}_announcements.parquet"
        out_feat = FEATURES_DIR / f"{ticker}_bse_events.parquet"

        # Load trading dates from indicator file
        ind_file = ind_dir / f"{ticker}_NS.csv"
        if not ind_file.exists():
            log.warning(f"[{ticker}] No indicator file.")
            continue
        ind_df = pd.read_csv(ind_file, index_col=0, parse_dates=True).sort_index()
        trading_dates = ind_df.index.normalize()

        # Load or fetch announcements
        if out_ann.exists():
            df_ann = pd.read_parquet(out_ann)
        elif scrip_code:
            df_ann = fetch_bse_announcements(ticker, scrip_code, from_date, to_date)
            if df_ann is not None:
                df_ann.to_parquet(out_ann)
            if throttle:
                time.sleep(0.5)
        else:
            log.info(f"[{ticker}] No BSE scrip code — using zero features.")
            df_ann = None

        feats = encode_bse_events(df_ann, trading_dates)
        feats.to_parquet(out_feat)
        log.info(f"[{ticker}] BSE features saved → {out_feat}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build BSE corporate event features")
    parser.add_argument("--tickers",  nargs="+", default=["all"])
    parser.add_argument("--cutoff",   default="2024-10-01")
    parser.add_argument("--throttle", action="store_true",
                        help="Throttle BSE API calls (2 req/sec)")
    parser.add_argument("--device",   default="auto")
    args = parser.parse_args()

    from utils.config import SECTOR_MAP
    all_tickers = list(SECTOR_MAP.keys())
    tickers = all_tickers if args.tickers == ["all"] else args.tickers

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\n=== Sanity check: BSE event encoding ===")
    mock_ann = pd.DataFrame({
        "ann_date": pd.to_datetime(["2024-01-15", "2024-02-10"]),
        "CATEGORYNAME": ["RESULT", "DIVIDEND"],
        "DissemDT": ["2024-01-15", "2024-02-10"],
    })
    mock_dates = pd.bdate_range("2024-01-01", "2024-03-31")
    feats = encode_bse_events(mock_ann, mock_dates)
    PASS = set(BSE_EVENT_FEATURE_COLS).issubset(feats.columns)
    status = "PASS" if PASS else "FAIL"
    print(f"Encoded features shape: {feats.shape}")
    print(f"Result days found: {int(feats['bse_result_announced'].sum())}")
    print(f"Sanity check: {status}")
    log.info(f"build_bse_features.py sanity: {status}")

    build_all_bse(tickers, throttle=args.throttle)
