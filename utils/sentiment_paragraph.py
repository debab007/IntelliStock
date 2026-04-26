"""
LLM-powered sentiment narrative paragraph for IntelliStock.

Generates a 4-6 sentence, data-grounded English paragraph summarising
the current sentiment picture for a given stock.  All numerical facts
are passed explicitly in the prompt to prevent hallucination.

Backend priority (first available key wins):
  1. Gemini  — set GEMINI_API_KEY   (free tier: 15 req/min, 1M tok/day)
                uses google-genai SDK (pip install google-genai)
  2. Claude  — set ANTHROPIC_API_KEY (paid, ~$0.001 per paragraph)

Returns None gracefully when no key is set or any API error occurs.
"""

import os
import logging
import math
import textwrap
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Module-level client singletons (lazy-initialised)
_gemini_model    = None
_anthropic_client = None


# ── Backend: Gemini ───────────────────────────────────────────────────────────

def _get_gemini_client():
    """Return a cached google-genai Client, or None if unavailable."""
    global _gemini_model
    if _gemini_model is not None:
        return _gemini_model
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from google import genai
        _gemini_model = genai.Client(api_key=api_key)
        logger.info("Gemini client initialised (google-genai SDK).")
        return _gemini_model
    except ImportError:
        logger.warning(
            "google-genai not installed. Run: pip install google-genai"
        )
        return None
    except Exception as exc:
        logger.warning(f"Gemini init failed: {exc}")
        return None


# Models tried in order — full path required by v1beta endpoint
_GEMINI_MODEL_FALLBACKS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash-lite",
]


def _call_gemini(prompt: str, model_name: str = "gemini-2.0-flash") -> Optional[str]:
    """
    Call Gemini with automatic retry on 429 and model fallback chain.

    On a 429, parses the retryDelay from the error body and waits that
    many seconds before retrying the same model once.  If it still fails,
    moves to the next model in _GEMINI_MODEL_FALLBACKS.
    """
    import time
    import re

    client = _get_gemini_client()
    if client is None:
        return None

    # Build the ordered list: requested model first, then the rest
    models_to_try = [model_name] + [
        m for m in _GEMINI_MODEL_FALLBACKS if m != model_name
    ]

    for model in models_to_try:
        for attempt in range(2):   # up to 2 attempts per model (initial + 1 retry)
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                )
                text = response.text.strip()
                logger.info(
                    f"Sentiment narrative generated via Gemini API "
                    f"(model={model})."
                )
                return text

            except Exception as exc:
                exc_str = str(exc)
                is_429 = "429" in exc_str or "RESOURCE_EXHAUSTED" in exc_str

                if is_429 and attempt == 0:
                    # Extract retry delay from error message if present
                    match = re.search(r"retry in (\d+)", exc_str, re.IGNORECASE)
                    wait_s = int(match.group(1)) if match else 35
                    wait_s = min(wait_s, 60)   # cap at 60s
                    logger.warning(
                        f"Gemini 429 on {model} — "
                        f"waiting {wait_s}s then retrying ..."
                    )
                    time.sleep(wait_s)
                    continue   # retry same model

                elif is_429 and attempt == 1:
                    logger.warning(
                        f"Gemini 429 on {model} after retry — "
                        f"trying next model."
                    )
                    break   # move to next model in list

                else:
                    logger.warning(f"Gemini error on {model}: {exc}")
                    break   # non-429 error; try next model

    logger.warning("All Gemini models exhausted.")
    return None


# ── Backend: Anthropic Claude ─────────────────────────────────────────────────

def _get_anthropic_client():
    """Return a cached Anthropic client, or None if unavailable."""
    global _anthropic_client
    if _anthropic_client is not None:
        return _anthropic_client
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        import anthropic
        _anthropic_client = anthropic.Anthropic(api_key=api_key)
        logger.info("Anthropic client initialised.")
        return _anthropic_client
    except ImportError:
        logger.warning(
            "anthropic not installed. Run: pip install anthropic"
        )
        return None
    except Exception as exc:
        logger.warning(f"Anthropic init failed: {exc}")
        return None


def _call_anthropic(
    prompt: str,
    model: str = "claude-sonnet-4-6",
    max_tokens: int = 380,
) -> Optional[str]:
    client = _get_anthropic_client()
    if client is None:
        return None
    try:
        message = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = message.content[0].text.strip()
        logger.info("Sentiment narrative generated via Anthropic API.")
        return text
    except Exception as exc:
        logger.warning(f"Anthropic API call failed: {exc}")
        return None


# ── Shared helpers ────────────────────────────────────────────────────────────

def _score_label(score: float) -> str:
    if score >  0.20:  return "positive"
    if score < -0.20:  return "negative"
    return "neutral"


def _trend_label(momentum: float) -> str:
    if momentum >  0.05:  return "improving"
    if momentum < -0.05:  return "deteriorating"
    return "stable"


def _build_prompt(
    ticker: str,
    company_name: str,
    sent_features: dict,
    themes: dict,
    top_headlines: list,
    fusion_summaries: list,
) -> str:
    """
    Build the structured prompt.

    All numbers are injected explicitly so the model narrates only
    what it is given — no external market facts can be introduced.
    """
    s1d  = sent_features.get("Sent_Score_1d",  0.0)
    s5d  = sent_features.get("Sent_Score_5d",  0.0)
    s22d = sent_features.get("Sent_Score_22d", 0.0)
    smom = sent_features.get("Sent_Momentum",  0.0)
    svol = sent_features.get("Sent_Volume",    0.0)
    spos = sent_features.get("Sent_Pos_Ratio", 0.0)

    active_themes = [t for t, h in themes.items() if h]
    theme_str     = ", ".join(active_themes) if active_themes else "general market news"

    headline_block = "\n".join(
        f"  - {h}" for h in top_headlines[:3]
    ) if top_headlines else "  (no recent headlines retrieved)"

    pred_lines = []
    for s in fusion_summaries:
        delta_str = (
            f"+{s['conf_delta']:.1%}" if s["conf_delta"] >= 0
            else f"{s['conf_delta']:.1%}"
        )
        agree_tag = (
            "[agrees with model]"
            if s["model_signal"] == s["fused_signal"]
            else "[overrides model]"
        )
        pred_lines.append(
            f"  {s['label'].strip()}: model={s['model_signal']} "
            f"({s['model_conf']:.0%} conf) -> "
            f"sentiment-adjusted={s['fused_signal']} "
            f"({s['fused_conf']:.0%} conf, delta {delta_str}) {agree_tag}"
        )
    pred_block = (
        "\n".join(pred_lines)
        if pred_lines
        else "  (model predictions not available in standalone mode)"
    )

    today_str = pd.Timestamp.today().strftime("%Y-%m-%d")
    n_headlines = round(math.expm1(svol))

    return f"""You are a financial analyst writing a factual sentiment summary for a stock \
prediction dashboard. Narrate ONLY the data provided below. Do NOT introduce any \
external market prices, news, analyst ratings, or facts not present in this prompt.

STOCK:  {company_name} ({ticker})
DATE:   {today_str}

SENTIMENT DATA (computed from recent news headlines via FinBERT NLP model):
  Today's sentiment score (Sent_Score_1d) : {s1d:+.3f}  ({_score_label(s1d)})
  5-day rolling average  (Sent_Score_5d)  : {s5d:+.3f}  ({_score_label(s5d)})
  22-day rolling average (Sent_Score_22d) : {s22d:+.3f}  ({_score_label(s22d)})
  Sentiment momentum (5d - 22d)           : {smom:+.3f}  (trend is {_trend_label(smom)})
  News coverage volume                    : {n_headlines} headlines recently
  Positive headline ratio (5-day window)  : {spos:.0%}

DOMINANT NEWS THEMES DETECTED: {theme_str}

RECENT HEADLINE SAMPLES (most recent first):
{headline_block}

MODEL PREDICTIONS (ensemble BiLSTM + sentiment Bayesian fusion):
{pred_block}

WRITING INSTRUCTIONS:
Write exactly 4-6 sentences in professional financial English as a plain paragraph \
(no bullet points, no headers, no markdown). You MUST:
1. Open with the current sentiment tone using the actual score numbers (e.g. "+0.19").
2. Compare the 5-day vs 22-day score and describe what the momentum of {smom:+.3f} implies.
3. Reference at least one of the active themes ({theme_str}) and cite one specific \
headline text from the samples above if available.
4. State the model's prediction signals and whether sentiment reinforces or contradicts them.
5. Close with a one-sentence near-term directional implication.
Do NOT invent any prices, analyst names, rating changes, or news not shown above."""


# ── Public entry point ────────────────────────────────────────────────────────

def generate_sentiment_paragraph(
    ticker: str,
    company_name: str,
    sent_features: dict,
    themes: dict,
    top_headlines: list,
    fusion_summaries: list,
    gemini_model: str = "gemini-2.0-flash",
    claude_model: str = "claude-sonnet-4-6",
    max_tokens: int = 380,
) -> Optional[str]:
    """
    Generate a 4-6 sentence factual sentiment narrative.

    Tries Gemini first (GEMINI_API_KEY), then Claude (ANTHROPIC_API_KEY).
    Returns None if neither key is set or both calls fail.

    Parameters
    ----------
    ticker          : e.g. "RELIANCE.NS"
    company_name    : e.g. "Reliance Industries"
    sent_features   : dict from SentimentPipeline.get_sentiment_features()
    themes          : dict from SentimentAggregator.extract_themes()
    top_headlines   : list of raw headline strings, newest first
    fusion_summaries: list of dicts from sentiment_fusion.fusion_summary()
    gemini_model    : Gemini model name (default: gemini-2.0-flash, free tier)
    claude_model    : Claude model ID (fallback)
    max_tokens      : response length cap for Claude backend
    """
    has_gemini    = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())

    prompt = _build_prompt(
        ticker, company_name, sent_features,
        themes, top_headlines, fusion_summaries,
    )

    # Try Gemini first (free tier)
    if has_gemini:
        result = _call_gemini(prompt, model_name=gemini_model)
        if result:
            return result
        logger.warning("Gemini failed — trying Anthropic fallback.")

    # Try Anthropic
    if has_anthropic:
        result = _call_anthropic(prompt, model=claude_model, max_tokens=max_tokens)
        if result:
            return result
        logger.warning("Anthropic failed — falling back to template paragraph.")

    # Template fallback — always works, no API required
    logger.info(
        "Using template-based paragraph (no API key set or all backends failed)."
    )
    return _template_paragraph(
        ticker, company_name, sent_features,
        themes, top_headlines, fusion_summaries,
    )


def _template_paragraph(
    ticker: str,
    company_name: str,
    sent_features: dict,
    themes: dict,
    top_headlines: list,
    fusion_summaries: list,
) -> str:
    """
    Generate a factual sentiment paragraph from templates — no API needed.

    Produces a professional 4-5 sentence paragraph by filling structured
    templates with the actual FinBERT scores and headline data.
    Used as the final fallback when all LLM backends are unavailable.
    """
    s5d  = sent_features.get("Sent_Score_5d",  0.0)
    s22d = sent_features.get("Sent_Score_22d", 0.0)
    smom = sent_features.get("Sent_Momentum",  0.0)
    spos = sent_features.get("Sent_Pos_Ratio", 0.0)
    svol = sent_features.get("Sent_Volume",    0.0)

    tone = _score_label(s5d)
    trend = _trend_label(smom)
    n_headlines = round(math.expm1(svol))

    # Sentence 1: current tone with score
    s1 = (
        f"{company_name} ({ticker}) is showing {tone} news sentiment over the "
        f"past 5 days, with a FinBERT score of {s5d:+.2f} against a 22-day "
        f"baseline of {s22d:+.2f}."
    )

    # Sentence 2: momentum interpretation
    if abs(smom) < 0.05:
        s2 = "Sentiment has remained broadly stable over this period with no significant directional shift."
    elif smom > 0:
        s2 = (
            f"The sentiment momentum of {smom:+.2f} indicates conditions have been "
            f"improving recently relative to the longer-term average."
        )
    else:
        s2 = (
            f"The sentiment momentum of {smom:+.2f} signals a notable deterioration "
            f"in news tone compared to the longer-term baseline."
        )

    # Sentence 3: themes and headline
    active_themes = [t for t, h in themes.items() if h]
    if top_headlines and active_themes:
        theme_str = " and ".join(active_themes[:2])
        headline  = top_headlines[0][:80]
        s3 = (
            f"Coverage over the past {n_headlines} headline(s) is dominated by "
            f"{theme_str} themes; a representative headline reads: "
            f"\"{headline}\"."
        )
    elif top_headlines:
        headline = top_headlines[0][:80]
        s3 = (
            f"Among the {n_headlines} recent headline(s), the most prominent reads: "
            f"\"{headline}\"."
        )
    else:
        s3 = f"News volume is relatively low with {n_headlines} headline(s) retrieved."

    # Sentence 4: model alignment
    if fusion_summaries:
        fs = fusion_summaries[0]
        agree = fs["model_signal"] == fs["fused_signal"]
        if agree:
            s4 = (
                f"The ensemble model signals {fs['model_signal']} for the "
                f"{fs['label'].strip()} horizon at {fs['model_conf']:.0%} confidence; "
                f"sentiment reinforces this view, lifting adjusted confidence "
                f"to {fs['fused_conf']:.0%}."
            )
        else:
            s4 = (
                f"The ensemble model signals {fs['model_signal']} for the "
                f"{fs['label'].strip()} horizon at {fs['model_conf']:.0%} confidence, "
                f"but sentiment analysis overrides this to {fs['fused_signal']} "
                f"at {fs['fused_conf']:.0%} adjusted confidence."
            )
    else:
        pos_pct = int(spos * 100)
        s4 = (
            f"With {pos_pct}% of recent headlines carrying a positive tone, "
            f"the overall near-term sentiment picture is {'constructive' if spos > 0.5 else 'cautious'}."
        )

    # Sentence 5: directional implication
    if s5d > 0.15 and smom > 0:
        s5 = "Overall, the improving and positive sentiment environment offers a supportive backdrop for near-term price performance."
    elif s5d < -0.15 and smom < 0:
        s5 = "Overall, the deteriorating and negative sentiment environment warrants caution over the near-term horizon."
    elif s5d > 0.15:
        s5 = "Overall, while sentiment is currently positive, the flat momentum suggests monitoring for any reversal in news flow."
    elif s5d < -0.15:
        s5 = "Overall, while sentiment is currently negative, the stabilising momentum may limit further downside pressure."
    else:
        s5 = "Overall, the mixed sentiment signal suggests the market is awaiting a clearer directional catalyst."

    return " ".join([s1, s2, s3, s4, s5])


def format_paragraph_for_console(paragraph: str, width: int = 72) -> list:
    """Word-wrap a paragraph into console-aligned lines (2-space indent)."""
    wrapped = textwrap.wrap(paragraph, width=width)
    return [f"  {line}" for line in wrapped]
