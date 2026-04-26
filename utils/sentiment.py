"""
Sentiment data pipeline for IntelliStock.

Classes
-------
NewsHeadlineScraper
    Fetches headlines from Google News RSS and Yahoo Finance RSS.
    Both sources are free and require no API key.

FinBERTScorer
    Scores headline text with ProsusAI/finbert (HuggingFace).
    Model loaded lazily and cached at class level across calls.
    Outputs a continuous score in [-1, +1]:
        score = P(positive) - P(negative)

SentimentAggregator
    Groups scored headlines by date and computes 6 daily features:
        Sent_Score_1d   — today's count-weighted average FinBERT score
        Sent_Score_5d   — 5-day rolling mean
        Sent_Score_22d  — 22-day rolling mean
        Sent_Momentum   — Sent_Score_5d minus Sent_Score_22d
        Sent_Volume     — log(1 + n_headlines) per day
        Sent_Pos_Ratio  — fraction of positive headlines over 5 days

SentimentPipeline
    Cache-aware orchestrator (24-hour TTL).
    Cache files per ticker:
        data/sentiment/{SAFE_TICKER}_headlines.csv   — raw scored headlines
        data/sentiment/{SAFE_TICKER}_daily.csv       — aggregated features
    Entry point: get_sentiment_features(ticker) → dict
    Always returns safely (try/except wraps the whole pipeline).
"""

import os
import logging
import time
from datetime import datetime, timedelta, date
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Module-level lazy import holders ─────────────────────────────────────────
_feedparser = None

# ── Constants ─────────────────────────────────────────────────────────────────
FINBERT_MODEL_NAME  = "ProsusAI/finbert"
CACHE_MAX_AGE_HOURS = 24

# Keyword taxonomy for theme extraction (used by paragraph generator)
THEME_KEYWORDS = {
    "earnings": [
        "earnings", "profit", "revenue", "quarterly", "results",
        "Q1", "Q2", "Q3", "Q4", "EPS", "PAT", "EBITDA", "net income",
        "operating income", "margin", "guidance",
    ],
    "regulatory": [
        "SEBI", "RBI", "regulator", "compliance", "fine", "penalty",
        "investigation", "probe", "ban", "licence", "approval", "FDI",
    ],
    "macro": [
        "inflation", "interest rate", "GDP", "fiscal", "budget", "monsoon",
        "crude", "rupee", "dollar", "FII", "FPI", "DII", "foreign inflow",
    ],
    "sector": [
        "sector", "industry", "peers", "competition", "market share",
        "capacity", "expansion", "merger", "acquisition", "deal",
    ],
}


# ── NewsHeadlineScraper ───────────────────────────────────────────────────────

class NewsHeadlineScraper:
    """
    Pulls headlines from Google News RSS and Yahoo Finance RSS.
    Both endpoints are publicly available without an API key.

    Google News RSS is searched with the company name + "NSE stock" to
    target Indian equity coverage.  Yahoo Finance RSS is stock-specific.
    """

    GOOGLE_RSS_TEMPLATE = (
        "https://news.google.com/rss/search"
        "?q={query}+NSE+stock&hl=en-IN&gl=IN&ceid=IN:en"
    )
    YAHOO_RSS_TEMPLATE = "https://finance.yahoo.com/rss/headline?s={ticker}"

    def __init__(self, ticker: str, company_name: str):
        self.ticker       = ticker
        self.company_name = company_name

    def _ensure_feedparser(self):
        global _feedparser
        if _feedparser is None:
            import feedparser as _fp
            _feedparser = _fp

    def _fetch_rss(self, url: str, source_label: str) -> list:
        """
        Fetch one RSS feed and return [(pub_date, title), ...].
        Returns [] on any network or parse error — caller continues gracefully.
        """
        self._ensure_feedparser()
        try:
            feed    = _feedparser.parse(url)
            results = []
            for entry in feed.get("entries", []):
                title = getattr(entry, "title", "").strip()
                if not title:
                    continue
                pub = getattr(entry, "published_parsed", None)
                if pub:
                    try:
                        pub_date = date(pub.tm_year, pub.tm_mon, pub.tm_mday)
                    except Exception:
                        pub_date = date.today()
                else:
                    pub_date = date.today()
                results.append((pub_date, title))
            logger.debug(f"  {source_label}: {len(results)} entries from {url}")
            return results
        except Exception as exc:
            logger.warning(f"RSS fetch failed [{source_label}] {url}: {exc}")
            return []

    def fetch(self, lookback_days: int = 30) -> pd.DataFrame:
        """
        Fetch and merge headlines from both RSS sources.

        Parameters
        ----------
        lookback_days : keep headlines published within this many calendar days

        Returns
        -------
        pd.DataFrame with columns: date (datetime.date), headline (str), source (str)
        Deduplicated on exact headline text.  Sorted newest-first.
        Empty DataFrame if no headlines are found.
        """
        cutoff      = date.today() - timedelta(days=lookback_days)
        google_url  = self.GOOGLE_RSS_TEMPLATE.format(
            query=self.company_name.replace(" ", "+")
        )
        yahoo_url   = self.YAHOO_RSS_TEMPLATE.format(ticker=self.ticker)

        google_items = [
            (d, t, "google") for d, t in self._fetch_rss(google_url, "Google")
            if d >= cutoff
        ]
        # Small courtesy delay between the two requests
        time.sleep(1.5)
        yahoo_items = [
            (d, t, "yahoo") for d, t in self._fetch_rss(yahoo_url, "Yahoo")
            if d >= cutoff
        ]

        all_items = google_items + yahoo_items
        if not all_items:
            logger.warning(
                f"No headlines found for {self.ticker} ({self.company_name})"
            )
            return pd.DataFrame(columns=["date", "headline", "source"])

        df = pd.DataFrame(all_items, columns=["date", "headline", "source"])
        df = df.drop_duplicates(subset=["headline"])
        df = df.sort_values("date", ascending=False).reset_index(drop=True)
        logger.info(
            f"Fetched {len(df)} headlines for {self.ticker} "
            f"(google={len(google_items)}, yahoo={len(yahoo_items)})"
        )
        return df


# ── FinBERTScorer ─────────────────────────────────────────────────────────────

class FinBERTScorer:
    """
    Wraps ProsusAI/finbert for financial headline sentiment scoring.

    Score = P(positive) - P(negative) ∈ [-1, +1]
    Neutral predictions contribute 0 to the score.

    The HuggingFace pipeline is loaded lazily on the first call and cached
    as a class attribute so subsequent calls within the same process reuse
    the already-loaded model weights (saves ~440 MB reload on every call).

    Runs on CPU (device=-1).  truncation=True handles rare long snippets.
    """

    _pipeline = None   # class-level model cache

    @classmethod
    def _load_pipeline(cls):
        if cls._pipeline is None:
            try:
                from transformers import pipeline as hf_pipeline
            except ImportError:
                raise ImportError(
                    "transformers package not installed. "
                    "Run: pip install transformers torch"
                )
            logger.info(f"Loading FinBERT ({FINBERT_MODEL_NAME}) on CPU — "
                        "first run downloads ~440 MB to ~/.cache/huggingface/")
            cls._pipeline = hf_pipeline(
                "text-classification",
                model=FINBERT_MODEL_NAME,
                top_k=None,        # return all 3 class scores
                device=-1,         # CPU
                truncation=True,
                max_length=512,
            )
            logger.info("FinBERT loaded successfully.")
        return cls._pipeline

    def score(self, texts: list) -> list:
        """
        Score a list of headline strings with FinBERT.

        Parameters
        ----------
        texts : list of str

        Returns
        -------
        list of float in [-1, +1], one per input.
        Empty or whitespace-only strings return 0.0.
        Batches of 32 are processed to avoid CPU memory issues.
        On per-batch error, affected entries receive 0.0 (neutral fallback).
        """
        if not texts:
            return []

        # Replace empty strings so the pipeline doesn't error
        cleaned = [t if t.strip() else "neutral news" for t in texts]

        pipe   = self._load_pipeline()
        scores = []
        BATCH  = 32

        for i in range(0, len(cleaned), BATCH):
            batch = cleaned[i : i + BATCH]
            try:
                raw_outputs = pipe(batch)
                for item_scores in raw_outputs:
                    score_map = {
                        s["label"].lower(): s["score"]
                        for s in item_scores
                    }
                    weighted = (
                        score_map.get("positive", 0.0) * 1.0
                        + score_map.get("negative", 0.0) * -1.0
                        + score_map.get("neutral",  0.0) * 0.0
                    )
                    scores.append(float(weighted))
            except Exception as exc:
                logger.warning(
                    f"FinBERT scoring failed on batch {i // BATCH}: {exc}"
                )
                scores.extend([0.0] * len(batch))

        return scores


# ── SentimentAggregator ───────────────────────────────────────────────────────

class SentimentAggregator:
    """
    Aggregates a DataFrame of scored headlines into daily sentiment features.

    Input: headlines_df with columns [date, headline, source, sent_score]
    Output: DatetimeIndex DataFrame with 6 feature columns.
    """

    FEATURE_COLS = [
        "Sent_Score_1d",
        "Sent_Score_5d",
        "Sent_Score_22d",
        "Sent_Momentum",
        "Sent_Volume",
        "Sent_Pos_Ratio",
    ]

    def aggregate(self, headlines_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute 6 daily sentiment features from scored headlines.

        Missing days (weekends/holidays/no news) are filled with 0.0 and
        reindexed on a business-day calendar so rolling windows are correct.

        Returns
        -------
        pd.DataFrame indexed by pd.Timestamp, columns = FEATURE_COLS.
        Returns a single neutral row for today on empty input.
        """
        if headlines_df.empty or "sent_score" not in headlines_df.columns:
            return self._empty_features()

        df = headlines_df.copy()
        df["date"] = pd.to_datetime(df["date"])

        # Daily aggregation
        daily = (
            df.groupby("date")
            .agg(
                raw_score   =("sent_score", "mean"),
                n_headlines =("sent_score", "count"),
                n_positive  =("sent_score", lambda x: (x > 0.05).sum()),
            )
            .sort_index()
        )

        # Reindex on business days to fill gaps with neutral zeros
        bday_range = pd.bdate_range(
            start=daily.index.min(),
            end=pd.Timestamp.today().normalize(),
        )
        daily = daily.reindex(bday_range).fillna(
            {"raw_score": 0.0, "n_headlines": 0, "n_positive": 0}
        )

        daily["Sent_Score_1d"]  = daily["raw_score"]
        daily["Sent_Score_5d"]  = (
            daily["Sent_Score_1d"].rolling(5, min_periods=1).mean()
        )
        daily["Sent_Score_22d"] = (
            daily["Sent_Score_1d"].rolling(22, min_periods=1).mean()
        )
        daily["Sent_Momentum"]  = (
            daily["Sent_Score_5d"] - daily["Sent_Score_22d"]
        )
        daily["Sent_Volume"]    = np.log1p(daily["n_headlines"])

        roll_pos = daily["n_positive"].rolling(5, min_periods=1).sum()
        roll_n   = daily["n_headlines"].rolling(5, min_periods=1).sum()
        daily["Sent_Pos_Ratio"] = (
            roll_pos / roll_n.replace(0, np.nan)
        ).fillna(0.0)

        return daily[self.FEATURE_COLS]

    @staticmethod
    def _empty_features() -> pd.DataFrame:
        """Single neutral row for today — used when no headlines are available."""
        today = pd.Timestamp.today().normalize()
        return pd.DataFrame(
            {
                "Sent_Score_1d":  [0.0],
                "Sent_Score_5d":  [0.0],
                "Sent_Score_22d": [0.0],
                "Sent_Momentum":  [0.0],
                "Sent_Volume":    [0.0],
                "Sent_Pos_Ratio": [0.0],
            },
            index=[today],
        )

    @staticmethod
    def extract_themes(headlines_df: pd.DataFrame) -> dict:
        """
        Keyword scan over all headline text.

        Returns
        -------
        dict mapping theme_name → list of matching headline strings.
        Used by the paragraph generator to surface key narrative drivers.
        """
        found = {theme: [] for theme in THEME_KEYWORDS}
        if headlines_df.empty or "headline" not in headlines_df.columns:
            return found
        for _, row in headlines_df.iterrows():
            text = row["headline"].lower()
            for theme, keywords in THEME_KEYWORDS.items():
                if any(kw.lower() in text for kw in keywords):
                    found[theme].append(row["headline"])
        return found


# ── SentimentPipeline ─────────────────────────────────────────────────────────

class SentimentPipeline:
    """
    Cache-aware orchestrator for the full sentiment pipeline.

    Cache TTL is 24 hours.  On a cache hit the pipeline short-circuits:
      - daily CSV fresh  → load features directly (no FinBERT re-run)
      - headlines CSV fresh, daily stale → re-aggregate only
      - both stale → full scrape + score + aggregate

    get_sentiment_features() is the only public method callers need.
    It is fully wrapped in try/except so it never crashes predict.py.
    """

    def __init__(self, cache_dir: Optional[str] = None):
        if cache_dir is None:
            try:
                from utils.config import SENTIMENT_CACHE_DIR
                cache_dir = SENTIMENT_CACHE_DIR
            except ImportError:
                cache_dir = os.path.join("data", "sentiment")
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    # ── Path helpers ──────────────────────────────────────────────────────────

    def _safe_name(self, ticker: str) -> str:
        return ticker.replace(".", "_").replace("^", "").replace("=", "_")

    def _headlines_path(self, ticker: str) -> str:
        return os.path.join(self.cache_dir, f"{self._safe_name(ticker)}_headlines.csv")

    def _daily_path(self, ticker: str) -> str:
        return os.path.join(self.cache_dir, f"{self._safe_name(ticker)}_daily.csv")

    def _is_fresh(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        age_h = (
            datetime.now() - datetime.fromtimestamp(os.path.getmtime(path))
        ).total_seconds() / 3600
        return age_h < CACHE_MAX_AGE_HOURS

    # ── Public entry point ────────────────────────────────────────────────────

    def get_sentiment_features(self, ticker: str) -> dict:
        """
        Return today's 6 sentiment features for the given ticker.

        Always returns a dict — falls back to neutral values on any failure.
        Extra keys "_daily_df" and "_headlines_df" carry the full DataFrames
        for use by the paragraph generator and theme extractor.

        Parameters
        ----------
        ticker : NSE ticker, e.g. "RELIANCE.NS"

        Returns
        -------
        dict with keys: Sent_Score_1d, Sent_Score_5d, Sent_Score_22d,
                        Sent_Momentum, Sent_Volume, Sent_Pos_Ratio,
                        _daily_df, _headlines_df
        """
        try:
            return self._run_pipeline(ticker)
        except Exception as exc:
            logger.error(f"Sentiment pipeline failed for {ticker}: {exc}")
            return self._neutral_dict()

    # ── Pipeline stages ───────────────────────────────────────────────────────

    def _run_pipeline(self, ticker: str) -> dict:
        daily_path     = self._daily_path(ticker)
        headlines_path = self._headlines_path(ticker)

        # Fast path: daily features cache is fresh
        if self._is_fresh(daily_path):
            logger.info(f"Sentiment daily cache hit: {daily_path}")
            daily_df = pd.read_csv(daily_path, index_col=0, parse_dates=True)
            headlines_df = (
                pd.read_csv(headlines_path)
                if os.path.exists(headlines_path)
                else pd.DataFrame()
            )
            return self._extract_today(daily_df, headlines_df)

        # Medium path: headlines are fresh, only re-aggregate
        if self._is_fresh(headlines_path):
            logger.info(f"Sentiment headlines cache hit — re-aggregating: {headlines_path}")
            headlines_df = pd.read_csv(headlines_path)
            if "date" in headlines_df.columns:
                headlines_df["date"] = pd.to_datetime(headlines_df["date"]).dt.date
        else:
            # Full path: scrape + score + aggregate
            try:
                from utils.config import ticker_to_company
                company = ticker_to_company(ticker)
            except ImportError:
                company = ticker.replace(".NS", "").replace(".BO", "")

            logger.info(f"Scraping news for {ticker} ({company}) ...")
            scraper      = NewsHeadlineScraper(ticker, company)
            headlines_df = scraper.fetch(lookback_days=30)

            if not headlines_df.empty:
                logger.info(f"Scoring {len(headlines_df)} headlines with FinBERT ...")
                scorer = FinBERTScorer()
                headlines_df["sent_score"] = scorer.score(
                    headlines_df["headline"].tolist()
                )
                try:
                    headlines_df.to_csv(headlines_path, index=False)
                    logger.info(f"Headlines cached → {headlines_path}")
                except Exception as exc:
                    logger.warning(f"Could not write headlines cache: {exc}")

        # Aggregate to daily features
        aggregator = SentimentAggregator()
        daily_df   = aggregator.aggregate(headlines_df)

        try:
            daily_df.to_csv(daily_path)
            logger.info(f"Daily sentiment cached → {daily_path}")
        except Exception as exc:
            logger.warning(f"Could not write daily sentiment cache: {exc}")

        return self._extract_today(daily_df, headlines_df)

    # ── Result extraction ─────────────────────────────────────────────────────

    def _extract_today(
        self, daily_df: pd.DataFrame, headlines_df: pd.DataFrame
    ) -> dict:
        """Pull today's row (or nearest available) and package into a dict."""
        feature_cols = SentimentAggregator.FEATURE_COLS
        today        = pd.Timestamp.today().normalize()

        if not daily_df.empty:
            if today in daily_df.index:
                row = daily_df.loc[today]
            else:
                row = daily_df.iloc[-1]
                logger.info(
                    f"Today not in sentiment index; "
                    f"using {daily_df.index[-1].date()}"
                )
            result = {
                col: float(row[col]) for col in feature_cols if col in row.index
            }
        else:
            result = {col: 0.0 for col in feature_cols}

        result["_daily_df"]     = daily_df
        result["_headlines_df"] = headlines_df
        return result

    @staticmethod
    def _neutral_dict() -> dict:
        """Returned on any pipeline failure — keeps predict.py running."""
        return {
            "Sent_Score_1d":  0.0,
            "Sent_Score_5d":  0.0,
            "Sent_Score_22d": 0.0,
            "Sent_Momentum":  0.0,
            "Sent_Volume":    0.0,
            "Sent_Pos_Ratio": 0.0,
            "_daily_df":      pd.DataFrame(),
            "_headlines_df":  pd.DataFrame(),
        }
