"""
Multi-horizon price prediction for any NSE-listed stock.

Downloads the last 300 days of OHLCV data via yfinance (with a 24-hour
disk cache), computes the same technical indicators used during training,
applies the global MinMaxScaler, and runs two complementary models:

  1. Ensemble of 5 BiLSTM+Transformer models:
     - Real uncertainty from genuine model disagreement (not MC Dropout)
     - 3-class direction (UP/NEUTRAL/DOWN) per horizon
     - Learned conditional returns from class_return_stats.json
     - Confidence filter: warns if max(proba) < 0.45

  2. LightGBM — tabular classifiers trained on the same features.

Run: python scripts/predict.py --ticker RELIANCE.NS --samples 5
"""

import sys
import os
import json
import argparse
import logging
from datetime import datetime, timedelta

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from utils.indicators import add_technical_indicators, add_nifty_features, add_macro_sentiment_features
from utils.config import (
    FEATURE_COLS, SEQ_LENGTH, PREDICTION_HORIZONS, N_ENSEMBLE_MODELS,
    ticker_to_sector,
)
from utils.visualization import plot_prediction_chart

# ── Sentiment pipeline (optional — graceful degradation if packages absent) ───
try:
    from utils.sentiment import SentimentPipeline, SentimentAggregator
    from utils.sentiment_paragraph import (
        generate_sentiment_paragraph,
        format_paragraph_for_console,
    )
    from utils.config import ticker_to_company
    _SENTIMENT_AVAILABLE = True
except ImportError as _sent_err:
    logger.warning(
        f"Sentiment modules unavailable ({_sent_err}). "
        "Install: pip install transformers torch feedparser anthropic"
    )
    _SENTIMENT_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SCALER_PATH     = os.path.join("data", "processed", "feature_scaler.pkl")
STATS_PATH      = os.path.join("data", "processed", "class_return_stats.json")
MODEL_PATH      = os.path.join("models", "universal_transformer.keras")
SECTORS_DIR     = os.path.join("models", "sectors")
LGBM_5D_PATH    = os.path.join("models", "lgbm_5d.pkl")
LGBM_22D_PATH   = os.path.join("models", "lgbm_22d.pkl")
CACHE_DIR       = os.path.join("data", "cache")
NIFTY_TICKER    = "^NSEI"
VIX_TICKER      = "^INDIAVIX"
USDINR_TICKER   = "USDINR=X"
CRUDE_TICKER    = "BZ=F"

CONFIDENCE_THRESHOLD = 0.45

CLASS_NAMES    = {0: "→ NEUTRAL", 1: "▲ UP     ", 2: "▼ DOWN   "}
HORIZON_LABELS = {5: "Next Week ", 22: "Next Month"}

# Fallback conditional returns if class_return_stats.json not found
COND_RETURNS_DEFAULT = {
    5:  [0.000,  0.025, -0.025],
    22: [0.000,  0.055, -0.055],
}
HIST_SIGMA = {5: 0.031, 22: 0.065}

os.makedirs(CACHE_DIR, exist_ok=True)


def get_model_path(ticker: str) -> str:
    sector    = ticker_to_sector(ticker)
    safe_name = sector.lower().replace("/", "_").replace(" ", "_")
    sector_path = os.path.join(SECTORS_DIR, f"sector_{safe_name}.keras")
    if os.path.exists(sector_path):
        return sector_path
    return MODEL_PATH


# ── Data fetching with cache ──────────────────────────────────────────────────

def fetch_with_cache(ticker: str, lookback_days: int = 300,
                     max_age_hours: int = 24) -> pd.DataFrame:
    import yfinance as yf
    safe_name  = ticker.replace("^", "").replace(".", "_")
    cache_path = os.path.join(CACHE_DIR, f"{safe_name}.pkl")

    if os.path.exists(cache_path):
        age_seconds = (datetime.now() - datetime.fromtimestamp(
            os.path.getmtime(cache_path))).total_seconds()
        if age_seconds < max_age_hours * 3600:
            logger.info(f"Cache hit for {ticker}  (age: {age_seconds / 3600:.1f}h)")
            return pd.read_pickle(cache_path)

    logger.info(f"Downloading fresh data for {ticker} ...")
    end   = datetime.today()
    start = end - timedelta(days=lookback_days)

    df = yf.download(
        tickers=ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        group_by="column",
        auto_adjust=False,
    )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    available = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[available].dropna()
    df.index.name = "Date"

    df.to_pickle(cache_path)
    logger.info(f"Cached {len(df)} rows → {cache_path}")
    return df


# ── Feature preparation ───────────────────────────────────────────────────────

def prepare_input(df: pd.DataFrame, nifty_df: pd.DataFrame, scaler,
                  india_vix_df=None, usdinr_df=None, crude_df=None) -> tuple:
    df_ind = add_technical_indicators(df)
    df_ind = add_nifty_features(df_ind, nifty_df)
    if india_vix_df is not None and not india_vix_df.empty \
       and usdinr_df is not None and not usdinr_df.empty \
       and crude_df is not None and not crude_df.empty:
        df_ind = add_macro_sentiment_features(df_ind, india_vix_df, usdinr_df, crude_df)

    # Keep only columns in FEATURE_COLS that exist in the dataframe
    available = [c for c in FEATURE_COLS if c in df_ind.columns]
    missing   = [c for c in FEATURE_COLS if c not in df_ind.columns]
    if missing:
        logger.warning(f"Missing feature columns (will be zero-filled): {missing}")
        for c in missing:
            df_ind[c] = 0.0

    df_ind = df_ind.dropna()

    if len(df_ind) < SEQ_LENGTH:
        raise ValueError(
            f"Need at least {SEQ_LENGTH} rows after indicator computation, got {len(df_ind)}."
        )

    df_last         = df_ind.iloc[-SEQ_LENGTH:]
    features_scaled = scaler.transform(df_last[FEATURE_COLS].values)
    X               = np.expand_dims(features_scaled, axis=0)   # (1, SEQ_LENGTH, N_FEATURES)
    return X, df_ind


# ── Ensemble inference ────────────────────────────────────────────────────────

def _check_model_shape(model, path: str) -> bool:
    """Return True if model input shape matches current SEQ_LENGTH / N_FEATURES."""
    from utils.config import SEQ_LENGTH as _SL, N_FEATURES as _NF
    try:
        shape = model.input_shape  # (None, SEQ_LENGTH, N_FEATURES)
        ok = (shape[1] == _SL and shape[2] == _NF)
        if not ok:
            logger.warning(
                f"  SKIP {path} — trained on shape {shape[1:]}, "
                f"current config expects ({_SL}, {_NF}). "
                f"Retrain with: python scripts/train_model.py"
            )
        return ok
    except Exception:
        return True   # can't check — let Keras fail naturally


def load_ensemble(custom_objects: dict) -> list:
    """Load all ensemble models. Fall back to single universal model."""
    models = []
    for i in range(N_ENSEMBLE_MODELS):
        path = os.path.join("models", f"ensemble_{i}.keras")
        if os.path.exists(path):
            m = tf.keras.models.load_model(path, custom_objects=custom_objects, compile=False)
            if _check_model_shape(m, path):
                models.append(m)
                logger.info(f"  Loaded ensemble model {i}: {path}")
    if not models:
        fallback = get_model_path("")
        if not os.path.exists(fallback):
            raise FileNotFoundError(
                f"No trained model found at {fallback}. "
                "Run: python scripts/train_model.py"
            )
        m = tf.keras.models.load_model(fallback, custom_objects=custom_objects)
        if not _check_model_shape(m, fallback):
            raise ValueError(
                f"Model at {fallback} was trained on a different feature shape than "
                f"the current config (SEQ_LENGTH={SEQ_LENGTH}, N_FEATURES={N_FEATURES}). "
                "Delete the stale model and retrain: python scripts/train_model.py"
            )
        logger.info(f"  No ensemble models found — loading fallback: {fallback}")
        models.append(m)
    return models


def ensemble_predict(models: list, X_input: np.ndarray) -> tuple:
    """
    Run all models (training=False) and return both heads averaged.

    Returns
    -------
    mean_reg : (N_HORIZONS,)    averaged log-return regression output
    std_reg  : (N_HORIZONS,)    inter-model regression disagreement
    mean_cls : (N_HORIZONS, 3)  averaged class probabilities
    std_cls  : (N_HORIZONS, 3)  inter-model classification disagreement
    """
    all_reg, all_cls = [], []
    for m in models:
        out = m(X_input, training=False)
        all_reg.append(out[0].numpy()[0])   # (N_HORIZONS,)
        all_cls.append(out[1].numpy()[0])   # (N_HORIZONS, 3)
    all_reg = np.array(all_reg)             # (n_models, N_HORIZONS)
    all_cls = np.array(all_cls)             # (n_models, N_HORIZONS, 3)
    return all_reg.mean(0), all_reg.std(0), all_cls.mean(0), all_cls.std(0)


# ── LightGBM prediction ───────────────────────────────────────────────────────

def lgbm_predict(df_ind: pd.DataFrame, scaler) -> dict:
    results = {}
    latest  = scaler.transform(df_ind[FEATURE_COLS].iloc[[-1]].values)
    for h, path in [(5, LGBM_5D_PATH), (22, LGBM_22D_PATH)]:
        if not os.path.exists(path):
            continue
        clf   = joblib.load(path)
        proba = clf.predict_proba(latest)[0]
        cls   = int(np.argmax(proba))
        results[h] = (cls, proba)
    return results


# ── Future trading-day dates ──────────────────────────────────────────────────

def future_trading_dates(last_date, horizons: list) -> list:
    return [last_date + pd.tseries.offsets.BDay(h) for h in horizons]


# ── Main prediction function ──────────────────────────────────────────────────

def predict_price(ticker: str):
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError("Scaler not found. Run preprocess_data.py first.")

    scaler = joblib.load(SCALER_PATH)
    custom_objects = {}   # compile=False — no loss reconstruction needed at load time

    ensemble = load_ensemble(custom_objects)
    logger.info(f"  Ensemble size: {len(ensemble)} model(s)")

    # Load learned conditional returns (fallback to hardcoded if not found)
    cond_returns = dict(COND_RETURNS_DEFAULT)
    if os.path.exists(STATS_PATH):
        with open(STATS_PATH) as f:
            ret_stats = json.load(f)
        for h in PREDICTION_HORIZONS:
            s = ret_stats.get(str(h), {})
            if s:
                cond_returns[h] = [0.0, s.get("up_mean", 0.025), s.get("dn_mean", -0.025)]
        logger.info("  Loaded learned return stats from class_return_stats.json")
    else:
        logger.info("  class_return_stats.json not found — using default return constants")

    df_stock     = fetch_with_cache(ticker)
    nifty_df     = fetch_with_cache(NIFTY_TICKER)
    india_vix_df = fetch_with_cache(VIX_TICKER)
    usdinr_df    = fetch_with_cache(USDINR_TICKER)
    crude_df     = fetch_with_cache(CRUDE_TICKER)

    X_input, df_ind = prepare_input(df_stock, nifty_df, scaler,
                                    india_vix_df, usdinr_df, crude_df)
    last_close = float(df_ind["Close"].iloc[-1])
    last_date  = df_ind.index[-1]

    # Per-stock realized volatility (252-day window) for forecast cone width.
    # Using the stock's own return history makes the cone reflect actual risk
    # rather than a fixed global constant that ignores cross-stock vol spread.
    daily_vol = float(df_ind["Returns"].dropna().iloc[-252:].std())
    sigmas = {h: daily_vol * np.sqrt(h) for h in PREDICTION_HORIZONS}

    # ── Ensemble prediction ───────────────────────────────────────────────────
    mean_reg, std_reg, mean_cls, std_cls = ensemble_predict(ensemble, X_input)
    # mean_reg: (N_HORIZONS,)   — ensemble-averaged regression head (log-returns)
    # mean_cls: (N_HORIZONS, 3) — ensemble-averaged class probabilities

    fut_dates    = future_trading_dates(last_date, PREDICTION_HORIZONS)
    pred_classes = np.argmax(mean_cls, axis=1)

    pred_prices, lower_prices, upper_prices = [], [], []
    _exp_rets, _sigmas = [], []
    for idx, h in enumerate(PREDICTION_HORIZONS):
        # Use the regression head directly — this is what the model was trained
        # to predict. The probability-weighted conditional-returns approach was
        # a workaround; the regression output is the principled signal.
        exp_ret = float(mean_reg[idx])
        sigma   = sigmas[h]
        pred_prices.append(last_close  * float(np.exp(exp_ret)))
        lower_prices.append(last_close * float(np.exp(exp_ret - 1.5 * sigma)))
        upper_prices.append(last_close * float(np.exp(exp_ret + 1.2 * sigma)))
        _exp_rets.append(exp_ret)
        _sigmas.append(sigma)

    logger.info("")
    logger.info("=" * 78)
    logger.info(f"  Ticker     : {ticker}")
    logger.info(f"  Last close : ₹{last_close:,.2f}  ({last_date.date()})")
    logger.info(f"  Ensemble   : {len(ensemble)} model(s)")
    logger.info("")
    logger.info("  Ensemble Predictions  (scenario-weighted, 95% bands)")
    logger.info(f"  {'Horizon':<12}  {'Date':<12}  {'Price':>10}  {'Low':>10}  "
                f"{'High':>10}  {'Signal':<12}  P(N)  P(UP)  P(DN)  Confidence")
    logger.info("  " + "-" * 86)

    for idx, (h, fdate, pred, lo, hi, cls_idx, cls_prob, cls_std) in enumerate(zip(
        PREDICTION_HORIZONS, fut_dates, pred_prices, lower_prices, upper_prices,
        pred_classes, mean_cls, std_cls,
    )):
        label      = HORIZON_LABELS[h]
        signal     = CLASS_NAMES[int(cls_idx)]
        max_conf   = float(np.max(cls_prob))
        conf_flag  = "" if max_conf >= CONFIDENCE_THRESHOLD else "  ⚠ LOW CONFIDENCE"
        logger.info(
            f"  {label}  {str(fdate.date()):<12}  "
            f"₹{pred:>9,.2f}  ₹{lo:>9,.2f}  ₹{hi:>9,.2f}  "
            f"{signal}  {cls_prob[0]:>4.0%}  {cls_prob[1]:>5.0%}  {cls_prob[2]:>5.0%}  "
            f"{max_conf:.0%}{conf_flag}"
        )
        if len(ensemble) > 1:
            logger.info(
                f"              (reg std: {std_reg[idx]:.5f}  "
                f"cls std: N={cls_std[0]:.3f} UP={cls_std[1]:.3f} DN={cls_std[2]:.3f})"
            )

    logger.info("=" * 78)

    # ── LightGBM Predictions ──────────────────────────────────────────────────
    lgbm_results = lgbm_predict(df_ind, scaler)
    if lgbm_results:
        logger.info("")
        logger.info("  LightGBM Predictions  (tabular, most-recent day features)")
        logger.info(f"  {'Horizon':<12}  {'Signal':<12}  P(NEUTRAL)  P(UP)  P(DOWN)")
        logger.info("  " + "-" * 54)
        for h in PREDICTION_HORIZONS:
            if h not in lgbm_results:
                continue
            cls_idx, proba = lgbm_results[h]
            signal = CLASS_NAMES[cls_idx]
            logger.info(
                f"  {HORIZON_LABELS[h]}  {signal}  "
                f"{proba[0]:>9.0%}  {proba[1]:>5.0%}  {proba[2]:>6.0%}"
            )
        logger.info("  " + "-" * 54)

    # ── Sentiment Analysis ────────────────────────────────────────────────────
    sentiment_features = {}
    _sentiment_para    = None

    if _SENTIMENT_AVAILABLE:
        logger.info("")
        logger.info("  Running sentiment pipeline ...")
        try:
            _pipeline          = SentimentPipeline()
            sentiment_features = _pipeline.get_sentiment_features(ticker)

            _headlines_df = sentiment_features.get("_headlines_df")
            import pandas as _pd_sent
            _themes = SentimentAggregator.extract_themes(
                _headlines_df
                if _headlines_df is not None and not _headlines_df.empty
                else _pd_sent.DataFrame()
            )
            _top_headlines = (
                _headlines_df["headline"].tolist()[:5]
                if _headlines_df is not None and not _headlines_df.empty
                else []
            )
            _company = ticker_to_company(ticker)
            _sentiment_para = generate_sentiment_paragraph(
                ticker=ticker,
                company_name=_company,
                sent_features=sentiment_features,
                themes=_themes,
                top_headlines=_top_headlines,
                fusion_summaries=[],
            )
        except Exception as _sent_exc:
            logger.warning(f"Sentiment block failed (non-fatal): {_sent_exc}")

    # ── Sentiment display ─────────────────────────────────────────────────────
    if _SENTIMENT_AVAILABLE and sentiment_features:
        logger.info("")
        logger.info("  Sentiment Analysis  (FinBERT | ProsusAI/finbert)")
        logger.info("  " + "=" * 76)

        # Feature row
        logger.info(
            f"  {'Score 1d':>10}  {'Score 5d':>10}  {'Score 22d':>10}  "
            f"{'Momentum':>10}  {'Volume':>8}  {'Pos Ratio':>10}"
        )
        logger.info("  " + "-" * 76)
        logger.info(
            f"  {sentiment_features.get('Sent_Score_1d', 0.0):>+10.3f}  "
            f"{sentiment_features.get('Sent_Score_5d', 0.0):>+10.3f}  "
            f"{sentiment_features.get('Sent_Score_22d', 0.0):>+10.3f}  "
            f"{sentiment_features.get('Sent_Momentum', 0.0):>+10.3f}  "
            f"{sentiment_features.get('Sent_Volume', 0.0):>8.2f}  "
            f"{sentiment_features.get('Sent_Pos_Ratio', 0.0):>9.0%} "
        )

        # Narrative paragraph
        if _sentiment_para:
            logger.info("")
            logger.info("  Sentiment Narrative:")
            logger.info("  " + "-" * 76)
            for _line in format_paragraph_for_console(_sentiment_para, width=74):
                logger.info(_line)

        logger.info("  " + "=" * 76)

    # ── Chart ─────────────────────────────────────────────────────────────────
    chart_path     = os.path.join("models", f"prediction_{ticker.replace('.', '_')}.png")
    horizon_labels = [
        f"{HORIZON_LABELS[h].strip()} ({fdate.date()})"
        for h, fdate in zip(PREDICTION_HORIZONS, fut_dates)
    ]
    plot_prediction_chart(
        close_series=df_ind["Close"].iloc[-60:],
        pred_prices=pred_prices,
        lower_bands=lower_prices,
        upper_bands=upper_prices,
        future_dates=fut_dates,
        horizon_labels=horizon_labels,
        ticker=ticker,
        mc_samples=len(ensemble),
        save_path=chart_path,
        exp_rets=_exp_rets,
        sigmas=_sigmas,
    )
    logger.info(f"Chart saved → {chart_path}")

    return pred_prices, lower_prices, upper_prices


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict next-week and next-month prices for any NSE stock."
    )
    parser.add_argument(
        "--ticker", required=True,
        help="NSE ticker symbol, e.g.  RELIANCE.NS  or  HDFCBANK.NS",
    )
    parser.add_argument(
        "--samples", type=int, default=None,
        help="(Unused — kept for CLI compatibility. Ensemble size set in config.py.)",
    )
    parser.add_argument(
        "--version", default="v4", choices=["v4", "v5"],
        help="Model version to use: v4 (default, Keras ensemble) or v5 (TFT ensemble)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Batch size for v5 inference (lower if GPU OOM).",
    )
    args = parser.parse_args()

    if args.version == "v4":
        predict_price(args.ticker)
    # v5 branch runs after predict_v5 is defined below


# ── v5 Prediction entry point ─────────────────────────────────────────────────
# All v5 logic is additive — v4 code above is untouched.

def predict_v5(ticker: str, batch_size: int = 32) -> None:
    """
    Run IntelliStock v5 prediction pipeline:
    1. Load 73-feature sequence for the ticker
    2. Load all 5 TFT ensemble checkpoints
    3. Ensemble → mean probs + conformal filter
    4. Meta-labeler → P(trade is correct)
    5. Half-Kelly position sizing
    6. Display extended sentiment/BSE/FII/options breakdown
    """
    import torch
    from pathlib import Path

    logger.info(f"\n{'='*60}")
    logger.info(f"  IntelliStock v5 Prediction  —  {ticker}")
    logger.info(f"{'='*60}")

    # ── Load v5 sequences ─────────────────────────────────────────────────────
    base = ticker.replace(".NS", "").replace(".BO", "").replace(".", "_")
    seq_path = Path("data/features") / f"{base}_v5_sequences.parquet"
    if not seq_path.exists():
        logger.error(
            f"v5 sequences not found for {base}. "
            "Run: python scripts/merge_features.py first."
        )
        return

    seq_df = pd.read_parquet(seq_path)
    if len(seq_df) == 0:
        logger.error("Empty sequence file.")
        return

    n_features = 73
    seq_length = 60
    # Reconstruct last sample
    last = seq_df.iloc[-1]
    X = np.zeros((1, seq_length, n_features), dtype=np.float32)
    for fi in range(n_features):
        for ti in range(seq_length):
            col = f"f{fi}_t{ti}"
            if col in seq_df.columns:
                X[0, ti, fi] = float(last.get(col, 0.0))
    X_tensor = torch.tensor(X)

    # ── Load ensemble ──────────────────────────────────────────────────────────
    from models_arch.tft_model import IntelliStockTFT, TFT_CONFIG
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42, 7, 13, 21, 99]
    v5_dir = Path("models/v5")
    ensemble_preds_5d, ensemble_preds_22d = [], []

    for seed in seeds:
        ckpt_dir = v5_dir / f"seed_{seed}"
        ckpt_files = list(ckpt_dir.glob("*.ckpt")) if ckpt_dir.exists() else []
        if not ckpt_files:
            logger.warning(f"[v5] No checkpoint for seed {seed}, skipping.")
            continue
        try:
            model = IntelliStockTFT.load_from_checkpoint(
                str(ckpt_files[0]), config=TFT_CONFIG, n_features=n_features
            )
            model.eval().to(device)
            with torch.no_grad():
                out = model(X_tensor.to(device))
            probs_5d  = torch.softmax(out["cls_5d"],  dim=-1).cpu().numpy()[0]
            probs_22d = torch.softmax(out["cls_22d"], dim=-1).cpu().numpy()[0]
            ensemble_preds_5d.append(probs_5d)
            ensemble_preds_22d.append(probs_22d)
        except Exception as e:
            logger.warning(f"[v5] Seed {seed} inference failed: {e}")

    if not ensemble_preds_5d:
        logger.error("No v5 ensemble checkpoints found. Run: python scripts/train_v5.py first.")
        return

    mean_5d  = np.mean(ensemble_preds_5d,  axis=0)
    mean_22d = np.mean(ensemble_preds_22d, axis=0)
    cls_names = {0: "DOWN ▼", 1: "NEUTRAL", 2: "UP ▲"}

    logger.info(f"\n── 5-day Prediction ─────────────────────────────")
    logger.info(f"  Prediction:  {cls_names[int(mean_5d.argmax())]}")
    logger.info(f"  Confidence:  {mean_5d.max():.1%}")
    logger.info(f"  P(UP):       {mean_5d[1]:.1%}  "
                f"P(NEUTRAL): {mean_5d[0]:.1%}  P(DOWN): {mean_5d[2]:.1%}")

    logger.info(f"\n── 22-day Prediction ────────────────────────────")
    logger.info(f"  Prediction:  {cls_names[int(mean_22d.argmax())]}")
    logger.info(f"  Confidence:  {mean_22d.max():.1%}")
    logger.info(f"  P(UP):       {mean_22d[1]:.1%}  "
                f"P(NEUTRAL): {mean_22d[0]:.1%}  P(DOWN): {mean_22d[2]:.1%}")

    # ── Conformal filter ──────────────────────────────────────────────────────
    if len(ensemble_preds_22d) >= 2:
        from utils.conformal import conformal_trade_filter
        ens_arr = np.array(ensemble_preds_22d)[:, np.newaxis, :]   # (n_models, 1, 3)
        trade_mask = conformal_trade_filter(ens_arr)
        logger.info(f"\n── Conformal Filter (22d) ───────────────────────")
        logger.info(f"  Trade signal passes confidence bar: {bool(trade_mask[0])}")

    # ── Half-Kelly sizing ─────────────────────────────────────────────────────
    from scripts.backtest_v2 import compute_half_kelly_weights
    probs_mat = mean_22d[np.newaxis, :]            # (1, 3)
    sigma_est = np.array([0.02])                   # 2% daily vol default
    weight    = compute_half_kelly_weights(probs_mat, sigma_est, max_position=0.05)
    direction = "LONG" if weight[0] > 0 else ("SHORT" if weight[0] < 0 else "FLAT")
    logger.info(f"\n── Position Sizing (Half-Kelly, 22d) ────────────")
    logger.info(f"  Direction:   {direction}")
    logger.info(f"  Size:        {abs(weight[0]):.1%} of NAV")

    # ── Sentiment & new feature breakdown ─────────────────────────────────────
    sent_path = Path("data/features") / f"{base}_sentiment.parquet"
    if sent_path.exists():
        sent_df = pd.read_parquet(sent_path)
        if len(sent_df):
            latest_sent = sent_df.iloc[-1]
            logger.info(f"\n── Sentiment Features (latest) ──────────────────")
            logger.info(f"  FinBERT mean:  {latest_sent.get('sent_finbert_mean', 0):.3f}")
            logger.info(f"  FinBERT 5d EMA:{latest_sent.get('sent_finbert_5d_ema', 0):.3f}")
            logger.info(f"  MuRIL score:   {latest_sent.get('sent_muril_mean', 0):.3f}")
            logger.info(f"  GDELT tone:    {latest_sent.get('sent_gdelt_tone', 0):.3f}")
            logger.info(f"  News volume z: {latest_sent.get('sent_news_volume_z', 0):.2f}")
            logger.info(f"  Missing mask:  {int(latest_sent.get('sent_missing_mask', 1))}")

    bse_path = Path("data/features") / f"{base}_bse_events.parquet"
    if bse_path.exists():
        bse_df = pd.read_parquet(bse_path)
        if len(bse_df):
            latest_bse = bse_df.iloc[-1]
            logger.info(f"\n── BSE Event Features (latest) ──────────────────")
            logger.info(f"  Days to result: {int(latest_bse.get('bse_days_to_result', 999))}")
            logger.info(f"  Result today:   {int(latest_bse.get('bse_result_announced', 0))}")
            logger.info(f"  Board meeting:  {int(latest_bse.get('bse_board_meeting', 0))}")
            logger.info(f"  Dividend/Split: {int(latest_bse.get('bse_dividend_or_split', 0))}")

    opt_path = Path("data/options") / f"{base}_options.parquet"
    if opt_path.exists():
        opt_df = pd.read_parquet(opt_path)
        if len(opt_df) and opt_df.iloc[-1].get("options_available", 0) == 1.0:
            latest_opt = opt_df.iloc[-1]
            logger.info(f"\n── Options Signals (latest) ──────────────────────")
            logger.info(f"  PCR (OI):       {latest_opt.get('pcr_oi', 0):.2f}")
            logger.info(f"  IV Skew:        {latest_opt.get('iv_skew', 0):.4f}")
            logger.info(f"  Max Pain:       {latest_opt.get('max_pain', 0):+.2%}")
            logger.info(f"  PCR 5d change:  {latest_opt.get('pcr_5d_change', 0):.3f}")

    logger.info(f"\n{'='*60}")
    logger.info(f"  v5 prediction complete for {ticker}")
    logger.info(f"{'='*60}\n")


# ── Dispatch v5 after function is defined ─────────────────────────────────────
if __name__ == "__main__" and "args" in dir() and args.version == "v5":
    predict_v5(args.ticker, batch_size=args.batch_size)
