"""
IntelliStock v5 — Master feature merge pipeline.
Merges v4 indicator features with labels, sentiment, FII/DII, options, and BSE events.
Fits RobustScaler on TRAIN data only; builds (60, 73) sliding-window sequences.
Output: data/features/{ticker}_v5_sequences.parquet
"""
import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from tqdm import tqdm

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/sanity_checks.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

FEATURES_DIR  = Path("data/features")
FIIDII_PATH   = Path("data/fii_dii/fii_dii_daily.parquet")
OPTIONS_DIR   = Path("data/options")
IND_DIR       = Path("data/indicators")

from utils.config import (
    V4_FEATURE_COLS, V5_FEATURE_COLS, N_FEATURES_V5,
    SENTIMENT_FEATURE_COLS, BSE_EVENT_FEATURE_COLS,
    FII_DII_FEATURE_COLS, OPTIONS_FEATURE_COLS,
    SEQ_LENGTH, TEST_CUTOFF_DATE,
)


# ── Loaders ───────────────────────────────────────────────────────────────────

def _load_v4_features(ticker: str) -> Optional[pd.DataFrame]:
    """Load v4 indicator CSV for a ticker."""
    for suffix in (f"{ticker}_NS.csv", f"{ticker}.csv"):
        path = IND_DIR / suffix
        if path.exists():
            df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
            df.index = pd.to_datetime(df.index).normalize()
            return df
    return None


def _load_parquet_safe(path: Path) -> Optional[pd.DataFrame]:
    """Load a parquet file, returning None if missing or corrupt."""
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df.index = df.index.normalize()
        return df
    except Exception as e:
        log.warning(f"Failed to load {path}: {e}")
        return None


def load_v5_sequences(ticker: str) -> Optional[pd.DataFrame]:
    """Load pre-built v5 sequences parquet for a ticker."""
    path = FEATURES_DIR / f"{ticker}_v5_sequences.parquet"
    return _load_parquet_safe(path)


# ── Feature merge ─────────────────────────────────────────────────────────────

def merge_ticker_features(
    ticker: str,
    cutoff_date: str = TEST_CUTOFF_DATE,
) -> Optional[pd.DataFrame]:
    """
    Merge all feature sources for a ticker.
    Returns a daily DataFrame with V5_FEATURE_COLS + label columns.
    """
    v4_df = _load_v4_features(ticker)
    if v4_df is None:
        log.warning(f"[{ticker}] No v4 features, skipping.")
        return None

    trading_dates = v4_df.index

    # Ensure all v4 columns present (fill 0 for missing)
    for col in V4_FEATURE_COLS:
        if col not in v4_df.columns:
            v4_df[col] = 0.0
    merged = v4_df[V4_FEATURE_COLS].copy()

    # Labels
    label_path = FEATURES_DIR / f"{ticker}_labels.parquet"
    labels_df  = _load_parquet_safe(label_path)
    if labels_df is not None:
        for col in ("label_5d", "label_22d", "ret_5d", "ret_22d"):
            if col in labels_df.columns:
                merged[col] = labels_df[col].reindex(trading_dates)

    # Sentiment
    sent_path = FEATURES_DIR / f"{ticker}_sentiment.parquet"
    sent_df   = _load_parquet_safe(sent_path)
    for col in SENTIMENT_FEATURE_COLS:
        if sent_df is not None and col in sent_df.columns:
            merged[col] = sent_df[col].reindex(trading_dates, fill_value=0.0)
        else:
            merged[col] = 0.0

    # BSE events
    bse_path = FEATURES_DIR / f"{ticker}_bse_events.parquet"
    bse_df   = _load_parquet_safe(bse_path)
    for col in BSE_EVENT_FEATURE_COLS:
        if bse_df is not None and col in bse_df.columns:
            merged[col] = bse_df[col].reindex(trading_dates, fill_value=0.0)
        else:
            merged[col] = 0.0

    # FII/DII (market-wide)
    fiidii_df = _load_parquet_safe(FIIDII_PATH)
    for col in FII_DII_FEATURE_COLS:
        if fiidii_df is not None and col in fiidii_df.columns:
            merged[col] = fiidii_df[col].reindex(trading_dates, fill_value=0.0)
        else:
            merged[col] = 0.0

    # Options
    opt_path = OPTIONS_DIR / f"{ticker}_options.parquet"
    opt_df   = _load_parquet_safe(opt_path)
    for col in OPTIONS_FEATURE_COLS:
        if opt_df is not None and col in opt_df.columns:
            merged[col] = opt_df[col].reindex(trading_dates, fill_value=0.0)
        else:
            merged[col] = 0.0

    return merged


# ── Scaler + windowing ────────────────────────────────────────────────────────

def fit_scaler_on_train(
    merged_df: pd.DataFrame,
    cutoff_date: str,
) -> RobustScaler:
    """Fit RobustScaler on training data only (pre-cutoff). No leakage."""
    train = merged_df.loc[merged_df.index < cutoff_date, V5_FEATURE_COLS]
    assert len(train) > 0, "No training data before cutoff date."
    scaler = RobustScaler()
    scaler.fit(train.fillna(0.0))
    return scaler


def build_sequences(
    merged_df: pd.DataFrame,
    scaler: RobustScaler,
    seq_length: int = SEQ_LENGTH,
) -> tuple:
    """
    Build sliding windows of shape (n_samples, seq_length, n_features).
    Also returns aligned label arrays.
    Returns (X, y_5d, y_22d, dates).
    """
    feature_arr = scaler.transform(merged_df[V5_FEATURE_COLS].fillna(0.0))
    label_5d    = merged_df["label_5d"].values  if "label_5d"  in merged_df else np.zeros(len(merged_df))
    label_22d   = merged_df["label_22d"].values if "label_22d" in merged_df else np.zeros(len(merged_df))
    dates       = merged_df.index.values

    X, y5, y22, end_dates = [], [], [], []
    for i in range(seq_length, len(feature_arr)):
        X.append(feature_arr[i - seq_length : i])
        y5.append(label_5d[i])
        y22.append(label_22d[i])
        end_dates.append(dates[i])

    return np.array(X, dtype=np.float32), np.array(y5), np.array(y22), np.array(end_dates)


def log_feature_coverage(
    all_merged: dict,
    cutoff_date: str,
) -> None:
    """Log per-feature coverage stats for the 27 new v5 features."""
    new_cols = SENTIMENT_FEATURE_COLS + BSE_EVENT_FEATURE_COLS + FII_DII_FEATURE_COLS + OPTIONS_FEATURE_COLS
    rows = []
    for col in new_cols:
        real_pct_list = []
        for df in all_merged.values():
            if col in df.columns:
                n_real = df[col].notna().sum()
                real_pct_list.append(n_real / max(len(df), 1))
        avg = np.mean(real_pct_list) * 100 if real_pct_list else 0.0
        rows.append({"feature": col, "coverage_pct": round(avg, 1)})
    cov_df = pd.DataFrame(rows)
    print("\n-- v5 Feature Coverage -----------------------------")
    print(cov_df.to_string(index=False))


# ── Main ──────────────────────────────────────────────────────────────────────

def build_all_sequences(
    tickers: list,
    cutoff_date: str = TEST_CUTOFF_DATE,
    seq_length: int  = SEQ_LENGTH,
) -> None:
    """Build and save v5 sequences for all tickers."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    all_merged = {}

    for ticker in tqdm(tickers, desc="Merging features"):
        if (FEATURES_DIR / f"{ticker}_v5_sequences.parquet").exists():
            continue  # resume support
        merged = merge_ticker_features(ticker, cutoff_date)
        if merged is None:
            continue
        all_merged[ticker] = merged

    log_feature_coverage(all_merged, cutoff_date)

    for ticker, merged in tqdm(all_merged.items(), desc="Building sequences"):
        try:
            scaler = fit_scaler_on_train(merged, cutoff_date)
            X, y5, y22, dates = build_sequences(merged, scaler, seq_length)

            # Build all flat feature columns at once to avoid fragmentation
            flat_cols = {f"f{fi}_t{ti}": X[:, ti, fi]
                         for fi in range(X.shape[2])
                         for ti in range(X.shape[1])}
            out_df = pd.DataFrame({"date": dates, "y_5d": y5, "y_22d": y22, **flat_cols})

            out_path = FEATURES_DIR / f"{ticker}_v5_sequences.parquet"
            out_df.to_parquet(out_path, index=False)
            log.info(f"[{ticker}] Sequences saved → {out_path} shape={X.shape}")
        except Exception as e:
            log.error(f"[{ticker}] Sequence building failed: {e}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge all v5 features into sequences")
    parser.add_argument("--tickers", nargs="+", default=["all"])
    parser.add_argument("--cutoff",  default=TEST_CUTOFF_DATE)
    parser.add_argument("--device",  default="auto")
    args = parser.parse_args()

    from utils.config import SECTOR_MAP
    all_tickers = list(SECTOR_MAP.keys())
    tickers = all_tickers if args.tickers == ["all"] else args.tickers

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\n=== Sanity check: feature merge ===")
    print(f"V5_FEATURE_COLS count: {N_FEATURES_V5} (expected 73)")
    PASS = N_FEATURES_V5 == 73
    status = "PASS" if PASS else "FAIL"
    print(f"Sanity check: {status}")
    log.info(f"merge_features.py sanity: {status}")

    build_all_sequences(tickers, cutoff_date=args.cutoff)
