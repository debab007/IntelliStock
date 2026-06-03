"""
IntelliStock v5 — News sentiment feature builder.
Sources: Kaggle Indian Financial News, GDELT DOC 2.0, FinBERT scoring.
Produces 8 daily sentiment features per ticker → data/features/{ticker}_sentiment.parquet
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

KAGGLE_NEWS_PATH = "data/news/kaggle_indian_news.csv"
GDELT_DIR = Path("data/news/gdelt")
GDELT_COVERAGE_LOG = GDELT_DIR / "gdelt_coverage.log"
FEATURES_DIR = Path("data/features")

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


# ── FinBERT scorer (lazy-loaded) ──────────────────────────────────────────────

_finbert_pipeline = None


def _get_finbert():
    """Lazy-load FinBERT pipeline."""
    global _finbert_pipeline
    if _finbert_pipeline is None:
        from transformers import pipeline
        log.info("Loading FinBERT …")
        _finbert_pipeline = pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
            device=0 if _cuda_available() else -1,
            batch_size=32,
            truncation=True,
            max_length=128,
        )
    return _finbert_pipeline


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def score_finbert(texts: list[str]) -> list[float]:
    """
    Score headlines with FinBERT. Returns list of scores in [-1, +1].
    positive → +1, negative → -1, neutral → 0.
    Falls back to 0.0 on any error.
    """
    if not texts:
        return []
    try:
        pipe = _get_finbert()
        results = pipe(texts)
        score_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
        return [score_map.get(r["label"].lower(), 0.0) for r in results]
    except Exception as e:
        log.warning(f"FinBERT scoring failed: {e}")
        return [0.0] * len(texts)


# ── 2A — Kaggle Indian Financial News ────────────────────────────────────────

def load_kaggle_news() -> Optional[pd.DataFrame]:
    """Load Kaggle Indian Financial News CSV. Returns None if missing."""
    if not os.path.exists(KAGGLE_NEWS_PATH):
        print(
            f"\n[MISSING] {KAGGLE_NEWS_PATH}\n"
            "Download from: https://www.kaggle.com/datasets/hkapoor/"
            "indian-financial-news-articles-20032020\n"
            "Place the CSV at the path above, then re-run this script.\n"
        )
        return None
    df = pd.read_csv(KAGGLE_NEWS_PATH, low_memory=False)
    # Normalise text column
    for col in ("headline", "title", "Headline", "Title"):
        if col in df.columns:
            df = df.rename(columns={col: "headline"})
            break
    # Normalise date column
    for col in ("date", "Date", "published", "Published"):
        if col in df.columns:
            df["date"] = pd.to_datetime(df[col], errors="coerce")
            break
    df = df.dropna(subset=["date", "headline"])
    df["date"] = df["date"].dt.normalize()
    log.info(f"Loaded Kaggle news: {len(df):,} rows")
    return df


# ── 2B — GDELT DOC 2.0 ───────────────────────────────────────────────────────

def fetch_gdelt_tone(
    ticker: str,
    company_name: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Returns df with [date, gdelt_tone, gdelt_vol]. Handles empty results."""
    try:
        from gdeltdoc import GdeltDoc, Filters
    except ImportError:
        log.warning("gdeltdoc not installed. Run: pip install gdeltdoc")
        return pd.DataFrame()

    gd = GdeltDoc()
    f = Filters(
        keyword=f'"{company_name}"',
        start_date=start,
        end_date=end,
        theme="ECON_STOCKMARKET",
        country="India",
    )
    try:
        tone = gd.timeline_search("timelinetone", f)
        vol  = gd.timeline_search("timelinevolraw", f)
        if tone.empty or vol.empty:
            raise ValueError("Empty result")
        tone["date"] = pd.to_datetime(tone["datetime"]).dt.normalize()
        vol["date"]  = pd.to_datetime(vol["datetime"]).dt.normalize()
        merged = tone[["date", "tone"]].merge(vol[["date", "value"]], on="date", how="outer")
        merged = merged.rename(columns={"tone": "gdelt_tone", "value": "gdelt_vol"})
        merged["gdelt_tone"] = merged["gdelt_tone"] / 100.0  # normalize to [-1, +1]
        return merged.set_index("date").sort_index()
    except Exception as e:
        _log_gdelt_miss(ticker, str(e))
        return pd.DataFrame()


def _log_gdelt_miss(ticker: str, reason: str) -> None:
    GDELT_DIR.mkdir(parents=True, exist_ok=True)
    with open(GDELT_COVERAGE_LOG, "a") as f:
        f.write(f"{ticker}\t{reason}\n")
    log.debug(f"GDELT miss for {ticker}: {reason}")


def fetch_and_cache_gdelt(
    ticker: str,
    company_name: str,
    start: str = "2017-01-01",
    end: str = "2024-12-31",
) -> pd.DataFrame:
    """Load from cache or fetch GDELT data for a ticker."""
    tone_path = GDELT_DIR / f"{ticker}_tone.csv"
    vol_path  = GDELT_DIR / f"{ticker}_vol.csv"
    if tone_path.exists():
        df = pd.read_csv(tone_path, index_col=0, parse_dates=True)
        return df
    df = fetch_gdelt_tone(ticker, company_name, start, end)
    if not df.empty:
        df.to_csv(tone_path)
    return df


# ── 2D — Aggregate to daily sentiment features ────────────────────────────────

def build_ticker_sentiment(
    ticker: str,
    trading_dates: pd.DatetimeIndex,
    kaggle_df: Optional[pd.DataFrame],
    gdelt_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build 8 daily sentiment features for a single ticker.
    Missing days: sent_missing_mask=1, backward-fill up to 5 days,
    then fill with 60-day rolling mean.
    """
    from utils.ner_filter import filter_headlines

    rows = {}

    # ── FinBERT from Kaggle ───────────────────────────────────────────────────
    if kaggle_df is not None:
        try:
            filtered = filter_headlines(kaggle_df, ticker, text_col="headline")
            filtered = filtered.set_index("date").sort_index()
        except Exception:
            filtered = pd.DataFrame()
    else:
        filtered = pd.DataFrame()

    for dt in trading_dates:
        day_df = filtered.loc[dt:dt] if not filtered.empty else pd.DataFrame()
        if len(day_df) == 0:
            rows[dt] = {c: np.nan for c in SENTIMENT_FEATURE_COLS}
            rows[dt]["sent_missing_mask"] = 1.0
            continue

        scores = score_finbert(day_df["headline"].tolist())
        rows[dt] = {
            "sent_finbert_mean":  float(np.mean(scores)),
            "sent_finbert_std":   float(np.std(scores)) if len(scores) > 1 else 0.0,
            "sent_finbert_5d_ema": np.nan,  # filled below
            "sent_muril_mean":    0.0,      # updated in Step 5 pipeline
            "sent_news_volume_z": float(len(scores)),
            "sent_gdelt_tone":    np.nan,   # filled from GDELT
            "sent_missing_mask":  0.0,
            "sent_fls_count":     0.0,      # forward-looking statement count placeholder
        }

    result = pd.DataFrame.from_dict(rows, orient="index")
    result.index.name = "date"

    # ── Merge GDELT tone ──────────────────────────────────────────────────────
    if not gdelt_df.empty and "gdelt_tone" in gdelt_df.columns:
        result["sent_gdelt_tone"] = gdelt_df["gdelt_tone"].reindex(result.index)

    # ── 5d EMA of finbert_mean ────────────────────────────────────────────────
    result["sent_finbert_5d_ema"] = (
        result["sent_finbert_mean"]
        .bfill(limit=5)
        .ewm(span=5, min_periods=1).mean()
    )

    # ── Z-score of article volume ─────────────────────────────────────────────
    vol = result["sent_news_volume_z"]
    roll_mean = vol.rolling(20, min_periods=1).mean()
    roll_std  = vol.rolling(20, min_periods=1).std().replace(0, 1)
    result["sent_news_volume_z"] = (vol - roll_mean) / roll_std

    # ── Impute missing values ─────────────────────────────────────────────────
    for col in SENTIMENT_FEATURE_COLS:
        if col == "sent_missing_mask":
            result[col] = result[col].fillna(1.0)
            continue
        # 5-day backward fill, then 60-day rolling mean
        series = result[col].bfill(limit=5)
        roll60 = series.rolling(60, min_periods=1).mean()
        result[col] = series.fillna(roll60)
        result[col] = result[col].fillna(0.0)

    return result[SENTIMENT_FEATURE_COLS]


def build_all_sentiment(
    tickers: list,
    output_dir: str = "data/features",
    start: str = "2014-01-01",
    end: str = "2024-12-31",
    cutoff: str = "2024-10-01",
) -> None:
    """Build and save sentiment features for all tickers."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    kaggle_df = load_kaggle_news()

    # Build a shared trading dates index from the first available indicator file
    ind_dir = Path("data/indicators")
    trading_dates = None
    for p in ind_dir.glob("*_NS.csv"):
        df_tmp = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
        trading_dates = df_tmp.index.normalize()
        break
    if trading_dates is None:
        log.error("No indicator files found for trading calendar.")
        return

    from utils.config import TICKER_NAMES, COMPANY_NAME_MAP
    for ticker in tqdm(tickers, desc="News sentiment"):
        out_path = FEATURES_DIR / f"{ticker}_sentiment.parquet"

        # Skip already completed tickers (resume support)
        if out_path.exists():
            log.info(f"[{ticker}] Already done, skipping.")
            continue

        company = TICKER_NAMES.get(ticker, [COMPANY_NAME_MAP.get(ticker, ticker)])[0]

        try:
            gdelt_df = fetch_and_cache_gdelt(ticker, company, start, end)
        except Exception as e:
            log.warning(f"[{ticker}] GDELT fetch error: {e}. Using empty.")
            gdelt_df = pd.DataFrame()
        time.sleep(2)  # GDELT rate limit

        try:
            result = build_ticker_sentiment(ticker, trading_dates, kaggle_df, gdelt_df)
            result.to_parquet(out_path)
            log.info(f"[{ticker}] Sentiment saved → {out_path}")
        except Exception as e:
            log.error(f"[{ticker}] Failed: {e}. Skipping.")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build news sentiment features")
    parser.add_argument("--tickers", nargs="+", default=["all"])
    parser.add_argument("--cutoff", default="2024-10-01")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from utils.config import SECTOR_MAP
    all_tickers = list(SECTOR_MAP.keys())
    tickers = all_tickers if args.tickers == ["all"] else args.tickers

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\n=== Sanity check: news features ===")
    PASS = os.path.exists("data/indicators") and len(all_tickers) > 0
    status = "PASS" if PASS else "FAIL"
    print(f"Config tickers loaded: {len(all_tickers)}")
    print(f"Kaggle news present: {os.path.exists(KAGGLE_NEWS_PATH)}")
    print(f"Sanity check: {status}")
    log.info(f"build_news_features.py sanity: {status}")

    build_all_sentiment(tickers)
