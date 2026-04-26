"""
Standalone sentiment pipeline runner for IntelliStock.

Use this to test or warm the sentiment cache for a ticker independently
of the full prediction pipeline.

Usage
-----
    python scripts/run_sentiment.py --ticker RELIANCE.NS
    python scripts/run_sentiment.py --ticker TCS.NS --no-paragraph
    python scripts/run_sentiment.py --ticker HDFCBANK.NS --refresh

Options
-------
  --ticker        NSE ticker, e.g. RELIANCE.NS
  --no-paragraph  Skip Claude API paragraph generation
  --refresh       Delete cached files and force a full re-fetch

Set ANTHROPIC_API_KEY in your environment to enable paragraph generation.
"""

import sys
import os
import argparse
import logging

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _delete_cache(ticker: str):
    """Remove cached files to force a full re-fetch."""
    try:
        from utils.config import SENTIMENT_CACHE_DIR
        cache_dir = SENTIMENT_CACHE_DIR
    except ImportError:
        cache_dir = os.path.join("data", "sentiment")

    safe = ticker.replace(".", "_").replace("^", "").replace("=", "_")
    for suffix in ("_headlines.csv", "_daily.csv"):
        path = os.path.join(cache_dir, f"{safe}{suffix}")
        if os.path.exists(path):
            os.remove(path)
            logger.info(f"Deleted cache file: {path}")


def run(ticker: str, no_paragraph: bool = False, refresh: bool = False):
    from utils.sentiment import SentimentPipeline, SentimentAggregator
    from utils.sentiment_paragraph import (
        generate_sentiment_paragraph,
        format_paragraph_for_console,
    )
    from utils.config import ticker_to_company

    if refresh:
        _delete_cache(ticker)

    pipeline = SentimentPipeline()
    features = pipeline.get_sentiment_features(ticker)

    # ── Feature table ─────────────────────────────────────────────────────────
    print()
    print("=" * 62)
    print(f"  Sentiment Features  —  {ticker}")
    print("=" * 62)
    rows = [
        ("Sent_Score_1d",  "Today's FinBERT score (-1 to +1)"),
        ("Sent_Score_5d",  "5-day rolling average"),
        ("Sent_Score_22d", "22-day rolling average"),
        ("Sent_Momentum",  "5d − 22d (positive = improving)"),
        ("Sent_Volume",    "log(1 + n_headlines) coverage"),
        ("Sent_Pos_Ratio", "Positive headline ratio (5d)"),
    ]
    for key, desc in rows:
        val = features.get(key, 0.0)
        bar_fill = int(abs(val) * 20)
        bar = ("+" if val >= 0 else "-") * bar_fill + " " * (20 - bar_fill)
        print(f"  {key:<18}  {val:>+7.4f}  [{bar}]  {desc}")
    print("=" * 62)

    # ── Headline count ────────────────────────────────────────────────────────
    headlines_df = features.get("_headlines_df")
    import pandas as pd
    if headlines_df is not None and not headlines_df.empty:
        n = len(headlines_df)
        print(f"\n  {n} headline(s) retrieved over the past 30 days.")
        if "source" in headlines_df.columns:
            counts = headlines_df["source"].value_counts()
            for src, cnt in counts.items():
                print(f"    {src}: {cnt}")

        print("\n  Most recent headlines:")
        for _, row in headlines_df.head(5).iterrows():
            score_str = (
                f"  [{row['sent_score']:+.3f}]"
                if "sent_score" in row.index else ""
            )
            print(f"    {row['date']}  {score_str}  {row['headline'][:80]}")
    else:
        print("\n  No headlines found for this ticker.")

    # ── Themes ────────────────────────────────────────────────────────────────
    themes = SentimentAggregator.extract_themes(
        headlines_df if headlines_df is not None else pd.DataFrame()
    )
    active_themes = {t: h for t, h in themes.items() if h}
    if active_themes:
        print(f"\n  Detected themes: {', '.join(active_themes.keys())}")

    # ── Claude paragraph ──────────────────────────────────────────────────────
    if not no_paragraph:
        if True:   # always attempt — template fallback requires no key
            has_gemini    = bool(os.environ.get("GEMINI_API_KEY", "").strip())
            has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
            if has_gemini:
                backend = "Gemini"
            elif has_anthropic:
                backend = "Anthropic"
            else:
                backend = "template (no API key)"
            print(f"\n  Generating sentiment narrative [{backend}] ...")
            top_headlines = (
                headlines_df["headline"].tolist()[:5]
                if headlines_df is not None and not headlines_df.empty
                else []
            )
            company = ticker_to_company(ticker)
            paragraph = generate_sentiment_paragraph(
                ticker=ticker,
                company_name=company,
                sent_features=features,
                themes=themes,
                top_headlines=top_headlines,
                fusion_summaries=[],   # no model predictions in standalone mode
            )
            if paragraph:
                source = "[Gemini]" if has_gemini else "[Anthropic]" if has_anthropic else "[template]"
                print()
                print(f"  Sentiment Narrative {source}:")
                print("  " + "-" * 58)
                for line in format_paragraph_for_console(paragraph, width=70):
                    print(line)
                print()
            else:
                print("  [Paragraph generation failed — check logs]")

    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the IntelliStock sentiment pipeline for a single ticker."
    )
    parser.add_argument(
        "--ticker", required=True,
        help="NSE ticker symbol, e.g. RELIANCE.NS",
    )
    parser.add_argument(
        "--no-paragraph", action="store_true",
        help="Skip Claude API paragraph generation",
    )
    parser.add_argument(
        "--refresh", action="store_true",
        help="Delete cached files and force a full re-fetch",
    )
    args = parser.parse_args()
    run(args.ticker, no_paragraph=args.no_paragraph, refresh=args.refresh)
