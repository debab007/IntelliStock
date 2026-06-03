"""
NER-based ticker filtering for IntelliStock v5.
Checks whether a headline mentions a given company using alias matching.
"""
import re
from functools import lru_cache
from typing import Optional


def _build_pattern(aliases: list[str]) -> re.Pattern:
    """Compile a case-insensitive word-boundary pattern for all aliases."""
    escaped = [re.escape(a) for a in sorted(aliases, key=len, reverse=True)]
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


@lru_cache(maxsize=256)
def _get_pattern(ticker: str) -> Optional[re.Pattern]:
    """Return cached regex pattern for a ticker symbol."""
    from utils.config import TICKER_NAMES
    aliases = TICKER_NAMES.get(ticker)
    if not aliases:
        return None
    return _build_pattern(aliases)


def headline_matches_ticker(headline: str, ticker: str) -> bool:
    """
    Return True if the headline mentions the company associated with ticker.
    Uses word-boundary regex against all registered aliases.
    """
    pattern = _get_pattern(ticker)
    if pattern is None:
        # Fallback: check ticker symbol itself
        fallback = re.compile(r"\b" + re.escape(ticker) + r"\b", re.IGNORECASE)
        return bool(fallback.search(headline))
    return bool(pattern.search(headline))


def filter_headlines(
    df,             # DataFrame with a 'headline' or 'title' column
    ticker: str,
    text_col: str = None,
) -> "pd.DataFrame":
    """
    Filter a DataFrame of headlines to only rows mentioning ticker.
    Auto-detects 'headline' or 'title' column if text_col is None.
    """
    import pandas as pd
    if text_col is None:
        for candidate in ("headline", "title", "text", "Headline", "Title"):
            if candidate in df.columns:
                text_col = candidate
                break
    if text_col is None:
        raise ValueError(f"Cannot find text column in {list(df.columns)}")
    mask = df[text_col].fillna("").apply(lambda h: headline_matches_ticker(h, ticker))
    return df[mask].copy()
