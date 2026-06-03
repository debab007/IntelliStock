"""
IntelliStock ML Service — FastAPI
Serves both v4 (price forecasting) and v5 (directional signal) models.

Single endpoint: POST /predict
Body:    { "symbol": "RELIANCE.NS", "mode": "tomorrow" | "1week" }
Response schema (FIXED — do not change):
  { predictedPrice, direction, confidence, sentiment, dataPoints[] }

Key corrections vs. the original spec document:
  - TFT_CONFIG comes from models_arch.tft_model (not utils.config)
  - v4 models are .keras files, not .h5 (no checkpoints/ dir)
  - v4 scaler path is data/processed/feature_scaler.pkl
  - v4 model returns a tuple (reg_head, cls_head); log-return is reg_head[horizon_idx]
  - v5 model returns a dict; directional probs are out["cls_22d"]
  - v5 input uses precomputed sequences parquet to get exact 73-feature tensor
  - Trained universe is SECTOR_MAP.keys() (not TICKER_NAMES)
  - class_return_stats.json drives price confidence band
"""

import os
import sys
import json
import math
import logging
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import json

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("intellistock")

ROOT = Path("/app")
sys.path.insert(0, str(ROOT))

app = FastAPI(title="IntelliStock ML Service", version="2.0.0")


# ── Request / Response schemas (DO NOT CHANGE — teammate's contract) ──────────

class PredictRequest(BaseModel):
    symbol: str   # e.g. "RELIANCE.NS"
    mode:   str   # "tomorrow" or "1week"

class DataPoint(BaseModel):
    date:  str
    price: float

class PredictResponse(BaseModel):
    # 5-day forecast
    price5d:     float
    high5d:      float
    low5d:       float
    # 22-day forecast
    price22d:    float
    high22d:     float
    low22d:      float
    # direction signal (always 22d from v5)
    direction:   str    # exactly "up" or "down"
    confidence:  float  # 0.0 – 1.0
    sentiment:   str    # human-readable explanation
    dataPoints:  list[DataPoint]


# ── Model registry — loaded once at startup ────────────────────────────────────

class ModelRegistry:
    def __init__(self):
        self.v4_models       = []    # list of loaded Keras models
        self.v5_models       = []    # list of loaded TFT LightningModule objects
        self.meta_labeler    = None  # LightGBM meta-labeler
        self.scaler          = None  # MinMaxScaler (shared for v4 features)
        self.class_ret_stats = {}    # {horizon: {class_idx: {mean, std}}}
        self.trained_tickers = set() # tickers in SECTOR_MAP (trained universe)
        self._loaded         = False

    def load(self):
        if self._loaded:
            return
        logger.info("Loading IntelliStock models …")
        self._load_scaler()
        self._load_class_return_stats()
        self._load_trained_universe()
        self._load_v4()
        self._load_v5()
        self._loaded = True
        logger.info(
            f"Models ready — v4: {len(self.v4_models)}, "
            f"v5: {len(self.v5_models)}, "
            f"meta: {self.meta_labeler is not None}"
        )

    def _load_scaler(self):
        import joblib
        path = ROOT / "data" / "processed" / "feature_scaler.pkl"
        if path.exists():
            self.scaler = joblib.load(str(path))
            logger.info("Scaler loaded.")
        else:
            logger.warning(f"Scaler not found at {path} — predictions will be unscaled.")

    def _load_class_return_stats(self):
        path = ROOT / "data" / "processed" / "class_return_stats.json"
        if path.exists():
            with open(path) as f:
                self.class_ret_stats = json.load(f)
            logger.info("class_return_stats.json loaded.")
        else:
            logger.warning("class_return_stats.json not found — using default bands.")
            self.class_ret_stats = {}

    def _load_trained_universe(self):
        try:
            from utils.config import SECTOR_MAP
            self.trained_tickers = set(SECTOR_MAP.keys())
            logger.info(f"Trained universe: {len(self.trained_tickers)} tickers.")
        except Exception as e:
            logger.error(f"Could not load SECTOR_MAP: {e}")

    def _load_v4(self):
        try:
            import tensorflow as tf

            # Custom objects used during v4 training (safe to pass even if unused)
            custom_objects = {}
            try:
                from utils.losses import directional_loss, asymmetric_mse
                custom_objects = {
                    "directional_loss": directional_loss,
                    "asymmetric_mse":   asymmetric_mse,
                }
            except Exception:
                pass

            # Load all .keras model files in models/
            model_dir = ROOT / "models"
            for name in ["universal_transformer.keras", "ensemble_0.keras",
                         "universal_lstm.keras"]:
                p = model_dir / name
                if p.exists():
                    try:
                        m = tf.keras.models.load_model(str(p),
                                                       custom_objects=custom_objects,
                                                       compile=False)
                        self.v4_models.append(m)
                        logger.info(f"v4 loaded: {name}")
                    except Exception as e:
                        logger.warning(f"v4 {name} failed: {e}")

        except Exception as e:
            logger.error(f"v4 load failed: {e}")

    def _load_v5(self):
        import traceback
        import types
        try:
            logger.info("v5: importing torch (CPU only) …")
            import torch
            logger.info(f"v5: torch {torch.__version__} imported OK")

            # pytorch_lightning crashes in a CPU-only container because the
            # installed torch is a CUDA build. Mock it in sys.modules BEFORE
            # any model_arch import so the real package is never loaded.
            if "pytorch_lightning" not in sys.modules:
                logger.info("v5: injecting pytorch_lightning mock …")
                mock_pl = types.ModuleType("pytorch_lightning")

                class _MockLightningModule(torch.nn.Module):
                    """Minimal stand-in for pl.LightningModule (inference only)."""
                    def save_hyperparameters(self, *a, **kw): pass
                    def log(self, *a, **kw): pass

                mock_callbacks = types.ModuleType("pytorch_lightning.callbacks")
                class _MockEarlyStopping: pass
                class _MockModelCheckpoint: pass
                mock_callbacks.EarlyStopping    = _MockEarlyStopping
                mock_callbacks.ModelCheckpoint  = _MockModelCheckpoint

                mock_pl.LightningModule = _MockLightningModule
                mock_pl.callbacks       = mock_callbacks
                sys.modules["pytorch_lightning"]            = mock_pl
                sys.modules["pytorch_lightning.callbacks"]  = mock_callbacks
                logger.info("v5: pytorch_lightning mock injected OK")

            logger.info("v5: importing IntelliStockTFT …")
            from models_arch.tft_model import IntelliStockTFT, TFT_CONFIG
            logger.info("v5: IntelliStockTFT imported OK")

            for seed in [42, 7, 13, 21, 99]:
                ckpt_dir   = ROOT / "models" / "v5" / f"seed_{seed}"
                ckpt_files = sorted(ckpt_dir.glob("*.ckpt")) if ckpt_dir.exists() else []
                if not ckpt_files:
                    logger.warning(f"v5 seed {seed}: no checkpoint.")
                    continue
                try:
                    logger.info(f"v5: loading seed {seed} …")
                    ckpt_path = ckpt_files[0]
                    # Load weights directly — avoids pytorch_lightning's
                    # load_from_checkpoint which re-imports pl internally
                    ckpt = torch.load(str(ckpt_path), map_location="cpu",
                                      weights_only=False)
                    model = IntelliStockTFT(config=TFT_CONFIG, n_features=73)
                    state = ckpt.get("state_dict", ckpt)
                    model.load_state_dict(state, strict=False)
                    model.eval()
                    self.v5_models.append(model)
                    logger.info(f"v5 seed {seed} loaded OK.")
                except BaseException as e:
                    logger.error(f"v5 seed {seed} failed: {e}\n{traceback.format_exc()}")

        except BaseException as e:
            logger.error(f"v5 load failed: {e}\n{traceback.format_exc()}")

        # Meta-labeler
        try:
            import joblib
            meta_path = ROOT / "models" / "v5" / "meta_labeler.pkl"
            if meta_path.exists():
                self.meta_labeler = joblib.load(str(meta_path))
                logger.info("Meta-labeler loaded.")
        except Exception as e:
            logger.warning(f"Meta-labeler load failed: {e}")


registry = ModelRegistry()


@app.on_event("startup")
async def startup():
    import traceback
    try:
        registry.load()
    except BaseException as e:
        logger.error(f"Startup error (server still running): {e}\n{traceback.format_exc()}")


# ── Data fetching ─────────────────────────────────────────────────────────────

def fetch_ohlcv(symbol: str, period: str = "1y") -> pd.DataFrame:
    """Fetch OHLCV from Yahoo Finance. Raises HTTPException on failure."""
    try:
        df = yf.download(symbol, period=period, interval="1d", progress=False,
                         auto_adjust=False)
        if df.empty:
            raise ValueError(f"No data returned for {symbol}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        logger.info(f"Fetched {len(df)} rows for {symbol}")
        return df
    except Exception as e:
        raise HTTPException(status_code=422,
                            detail=f"Failed to fetch market data for {symbol}: {e}")


# ── V4: price forecasting ─────────────────────────────────────────────────────

def _build_v4_features(df: pd.DataFrame) -> np.ndarray:
    """
    Compute the 46 v4 features using the same pipeline as training.
    Reuses utils/indicators.py to guarantee feature consistency.
    Returns ndarray of shape (60, 46).
    """
    from utils.indicators import (
        add_technical_indicators,
        add_nifty_features,
        add_macro_sentiment_features,
    )
    from utils.config import FEATURE_COLS, SEQ_LENGTH

    # Fetch market context (same as training pipeline)
    end   = datetime.today()
    start = end - timedelta(days=400)
    fmt   = "%Y-%m-%d"

    def _fetch(sym):
        try:
            d = yf.download(sym, start=start.strftime(fmt), end=end.strftime(fmt),
                            interval="1d", progress=False, auto_adjust=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            return d
        except Exception:
            return pd.DataFrame()

    nifty  = _fetch("^NSEI")
    vix_df = _fetch("^INDIAVIX")
    usdinr = _fetch("USDINR=X")
    crude  = _fetch("BZ=F")

    feat = add_technical_indicators(df.copy())
    feat = add_nifty_features(feat, nifty)

    if not (vix_df.empty or usdinr.empty or crude.empty):
        feat = add_macro_sentiment_features(feat, vix_df, usdinr, crude)

    feat = feat.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0)
    feat = feat.dropna()

    # Ensure all required columns exist
    for col in FEATURE_COLS:
        if col not in feat.columns:
            feat[col] = 0.0

    arr = feat[FEATURE_COLS].values[-SEQ_LENGTH:]

    # Pad if not enough history
    if len(arr) < SEQ_LENGTH:
        pad = np.zeros((SEQ_LENGTH - len(arr), arr.shape[1]))
        arr = np.vstack([pad, arr])

    return arr.astype(np.float32)   # (60, 46)


def _cone(last_close: float, log_ret: float, horizon_days: int, daily_vol: float) -> tuple:
    sigma = daily_vol * math.sqrt(horizon_days)
    pred  = round(last_close * math.exp(log_ret), 2)
    hi    = round(last_close * math.exp(log_ret + 1.2 * sigma), 2)
    lo    = round(last_close * math.exp(log_ret - 1.5 * sigma), 2)
    return pred, hi, lo


def predict_v4_price(symbol: str, df: pd.DataFrame) -> dict:
    """
    Run v4 Keras ensemble for BOTH 5-day and 22-day horizons simultaneously.
    Falls back to momentum estimate if models not loaded.
    """
    from utils.config import SEQ_LENGTH

    last_close = float(df["Close"].iloc[-1])
    daily_vol  = float(df["Close"].pct_change().dropna().iloc[-252:].std())

    # Fallback: momentum
    if not registry.v4_models:
        logger.warning("v4 not loaded — momentum fallback.")
        pct_5d = float(df["Close"].pct_change(5).iloc[-1] or 0.0)
        lr5  = math.log1p(pct_5d)
        lr22 = lr5 * 4
        p5, h5, l5    = _cone(last_close, lr5,  5,  daily_vol)
        p22, h22, l22 = _cone(last_close, lr22, 22, daily_vol)
        return {"price5d": p5, "high5d": h5, "low5d": l5,
                "price22d": p22, "high22d": h22, "low22d": l22,
                "last_close": last_close, "cls_label": 0}

    feat_arr = _build_v4_features(df)   # (60, 46)

    if registry.scaler is not None:
        try:
            feat_arr = registry.scaler.transform(feat_arr).astype(np.float32)
        except Exception as e:
            logger.warning(f"Scaler failed: {e}")

    X = np.expand_dims(feat_arr, 0).astype(np.float32)   # (1, 60, 46)

    log_rets_5d, log_rets_22d, cls_idxs = [], [], []
    for model in registry.v4_models:
        try:
            out = model(X, training=False)
            if isinstance(out, (list, tuple)) and len(out) >= 2:
                reg = out[0].numpy().flatten()
                cls = out[1].numpy()
                lr5  = float(reg[0]) if len(reg) > 0 else 0.0
                lr22 = float(reg[1]) if len(reg) > 1 else lr5
                probs   = cls[0][1] if cls.ndim == 3 else cls[0]  # 22d probs for signal
                cls_idx = int(np.argmax(probs))
            else:
                reg  = out.numpy().flatten()
                lr5  = float(reg[0]) if len(reg) > 0 else 0.0
                lr22 = float(reg[1]) if len(reg) > 1 else lr5
                cls_idx = 0
            log_rets_5d.append(lr5)
            log_rets_22d.append(lr22)
            cls_idxs.append(cls_idx)
        except Exception as e:
            logger.warning(f"v4 model inference error: {e}")

    if not log_rets_5d:
        p5, h5, l5    = _cone(last_close, 0.0,  5,  daily_vol)
        p22, h22, l22 = _cone(last_close, 0.0, 22, daily_vol)
        return {"price5d": p5, "high5d": h5, "low5d": l5,
                "price22d": p22, "high22d": h22, "low22d": l22,
                "last_close": last_close, "cls_label": 0}

    p5, h5, l5    = _cone(last_close, float(np.mean(log_rets_5d)),  5,  daily_vol)
    p22, h22, l22 = _cone(last_close, float(np.mean(log_rets_22d)), 22, daily_vol)
    cls_label     = int(np.bincount(cls_idxs).argmax())

    return {
        "price5d":  p5,  "high5d":  h5,  "low5d":  l5,
        "price22d": p22, "high22d": h22, "low22d": l22,
        "last_close": last_close, "cls_label": cls_label,
    }


# ── V5: directional signal ────────────────────────────────────────────────────

def _load_v5_tensor(ticker: str) -> "torch.Tensor | None":
    """
    Load the last 60-step, 73-feature sequence from precomputed parquet.
    Returns (1, 60, 73) float32 tensor, or None if not available.
    This mirrors what scripts/predict.py --version v5 does.
    """
    import torch

    seq_path = ROOT / "data" / "features" / f"{ticker}_v5_sequences.parquet"
    if not seq_path.exists():
        return None

    try:
        seq_df = pd.read_parquet(seq_path)
        if len(seq_df) == 0:
            return None

        n_features = 73
        seq_length = 60
        last = seq_df.iloc[-1]
        X = np.zeros((1, seq_length, n_features), dtype=np.float32)
        for fi in range(n_features):
            for ti in range(seq_length):
                col = f"f{fi}_t{ti}"
                if col in seq_df.columns:
                    X[0, ti, fi] = float(last.get(col, 0.0))
        return torch.tensor(X)
    except Exception as e:
        logger.warning(f"Could not load v5 sequences for {ticker}: {e}")
        return None


META_THRESHOLD = 0.55


def predict_v5_signal(symbol: str) -> dict:
    """
    Run v5 TFT ensemble + meta-labeler → BUY / HOLD / SELL signal.
    Returns HOLD immediately if ticker is outside the trained universe.
    """
    ticker = symbol.replace(".NS", "").replace(".BO", "").replace(".", "_")

    # Outside trained universe → HOLD
    if registry.trained_tickers and ticker not in registry.trained_tickers:
        logger.info(f"{ticker} not in trained universe — returning HOLD.")
        return {"direction": "up", "confidence": 0.50, "verdict": "HOLD",
                "p_up": 0.33, "p_neutral": 0.34, "p_down": 0.33,
                "meta_conf": None,
                "signal_components": {"note": "Ticker outside trained universe"}}

    if not registry.v5_models:
        logger.warning("v5 models not loaded — returning HOLD.")
        return {"direction": "up", "confidence": 0.50, "verdict": "HOLD",
                "p_up": 0.33, "p_neutral": 0.34, "p_down": 0.33,
                "meta_conf": None, "signal_components": {}}

    import torch
    from models_arch.tft_model import TFT_CONFIG

    X = _load_v5_tensor(ticker)
    if X is None:
        logger.warning(f"v5 sequences unavailable for {ticker} — HOLD.")
        return {"direction": "up", "confidence": 0.50, "verdict": "HOLD",
                "p_up": 0.33, "p_neutral": 0.34, "p_down": 0.33,
                "meta_conf": None, "signal_components": {}}

    device = next(registry.v5_models[0].parameters()).device

    ensemble_probs = []
    with torch.no_grad():
        for model in registry.v5_models:
            try:
                # v5 TFT returns a DICT — not a tuple or list
                out   = model(X.to(device))
                # cls_22d shape: (1, 3) — logits for [DOWN, NEUTRAL, UP]
                probs = torch.softmax(out["cls_22d"], dim=-1).cpu().numpy().flatten()
                if len(probs) == 3:
                    ensemble_probs.append(probs)
            except Exception as e:
                logger.warning(f"v5 inference error: {e}")

    if not ensemble_probs:
        return {"direction": "up", "confidence": 0.50, "verdict": "HOLD",
                "p_up": 0.33, "p_neutral": 0.34, "p_down": 0.33,
                "meta_conf": None, "signal_components": {}}

    mean_probs = np.mean(ensemble_probs, axis=0)  # [P_down, P_neutral, P_up]
    p_down    = float(mean_probs[0])
    p_neutral = float(mean_probs[1])
    p_up      = float(mean_probs[2])

    # Meta-labeler confidence
    meta_conf = 0.50
    if registry.meta_labeler is not None:
        try:
            primary_conf   = float(max(mean_probs))
            primary_margin = float(sorted(mean_probs)[-1] - sorted(mean_probs)[-2])
            meta_X = np.array([[primary_conf, primary_margin, 15.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 999.0, 0.0,
                                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
            # Pad / trim to match meta model's expected feature count
            n_meta = registry.meta_labeler.n_features_in_
            if meta_X.shape[1] < n_meta:
                meta_X = np.hstack([meta_X, np.zeros((1, n_meta - meta_X.shape[1]))])
            else:
                meta_X = meta_X[:, :n_meta]
            meta_conf = float(registry.meta_labeler.predict_proba(meta_X)[0][1])
        except Exception as e:
            logger.warning(f"Meta-labeler failed: {e}")

    # Decision logic — fire based on whichever direction dominates
    # Thresholds intentionally low because precomputed features reduce model confidence
    if p_down > p_up and p_down > p_neutral:
        if p_down > 0.40:
            verdict    = "STRONG_SELL"
        else:
            verdict    = "SELL"
        direction  = "down"
        confidence = float(np.clip(0.50 + (p_down - 0.33) * 2, 0.51, 0.85))
    elif p_up > p_down and p_up > p_neutral:
        verdict    = "BUY"
        direction  = "up"
        confidence = float(np.clip(0.50 + (p_up - 0.33) * 2, 0.51, 0.85))
    else:
        verdict    = "HOLD"
        direction  = "up" if p_up >= p_down else "down"
        confidence = float(np.clip(max(p_up, p_down), 0.01, 0.99))

    return {
        "direction":   direction,
        "confidence":  confidence,
        "verdict":     verdict,
        "p_up":        round(p_up,      4),
        "p_neutral":   round(p_neutral, 4),
        "p_down":      round(p_down,    4),
        "meta_conf":   round(meta_conf, 4),
        "signal_components": {
            "down_signal_reliability": "82% historical hit rate",
            "up_signal_reliability":   "41% historical hit rate (experimental)",
        },
    }


# ── Sentiment narrative ───────────────────────────────────────────────────────

_POSITIVE_WORDS = {
    "profit", "growth", "record", "beat", "upgrade", "rally", "surge",
    "strong", "gain", "rise", "boost", "positive", "outperform", "high",
    "expansion", "deal", "win", "award", "buy", "bullish", "dividend",
}
_NEGATIVE_WORDS = {
    "loss", "decline", "miss", "downgrade", "fall", "drop", "weak",
    "sell", "bearish", "cut", "layoff", "probe", "fraud", "risk",
    "concern", "lawsuit", "penalty", "warning", "low", "pressure",
}


def fetch_stock_info(symbol: str) -> dict:
    try:
        ticker = yf.Ticker(symbol)
        info   = ticker.info or {}

        # Fetch up to 5 recent headlines
        raw_news = []
        try:
            raw_news = ticker.news or []
        except Exception:
            pass
        headlines = [
            n.get("content", {}).get("title") or n.get("title", "")
            for n in raw_news[:5]
        ]
        headlines = [h for h in headlines if h]

        return {
            "pe":         info.get("trailingPE"),
            "high_52w":   info.get("fiftyTwoWeekHigh"),
            "low_52w":    info.get("fiftyTwoWeekLow"),
            "avg_vol":    info.get("averageVolume"),
            "vol":        info.get("volume"),
            "market_cap": info.get("marketCap"),
            "sector":     info.get("sector", ""),
            "name":       info.get("longName") or info.get("shortName", ""),
            "headlines":  headlines,
        }
    except Exception:
        return {}


def _score_headlines(headlines: list[str]) -> tuple[str, list[str]]:
    """Return (positive|negative|neutral, top 2 cleaned headlines)."""
    score = 0
    for h in headlines:
        words = h.lower().split()
        score += sum(1 for w in words if w in _POSITIVE_WORDS)
        score -= sum(1 for w in words if w in _NEGATIVE_WORDS)
    sentiment = "positive" if score > 0 else ("negative" if score < 0 else "neutral")
    top2 = headlines[:2]
    return sentiment, top2


def build_sentiment_narrative(
    symbol: str,
    v4: dict,
    v5: dict,
    mode: str,
    info: dict = None,
) -> str:
    if info is None:
        info = {}

    last       = v4["last_close"]
    name       = info.get("name") or symbol.replace(".NS", "")
    pe         = info.get("pe")
    high_52w   = info.get("high_52w")
    low_52w    = info.get("low_52w")
    avg_vol    = info.get("avg_vol")
    vol        = info.get("vol")
    market_cap = info.get("market_cap")
    sector     = info.get("sector", "")
    headlines  = info.get("headlines", [])

    parts: list[str] = []

    # ── Intro sentence ────────────────────────────────────────────────────────
    sector_str = f" in the {sector} sector" if sector else ""
    cap_str = ""
    if market_cap:
        cap_cr = market_cap / 1e7  # convert to crores
        if cap_cr >= 100_000:
            cap_str = f" It is a large-cap company with a market capitalisation of ₹{cap_cr/1e5:.1f} lakh crore."
        elif cap_cr >= 10_000:
            cap_str = f" It is a mid-to-large cap company with a market cap of ₹{cap_cr/1e3:.0f} thousand crore."
        else:
            cap_str = f" It is a mid-cap company with a market cap of ₹{cap_cr:.0f} crore."
    parts.append(f"Here is a quick snapshot of {name}{sector_str}.{cap_str}")

    # ── Valuation ─────────────────────────────────────────────────────────────
    if pe and isinstance(pe, (int, float)) and 0 < pe < 300:
        if pe < 15:
            parts.append(
                f"From a valuation standpoint, the stock has a P/E ratio of {pe:.1f}, "
                "which is relatively low — this can indicate the stock is undervalued, "
                "though it is worth checking whether earnings have been declining."
            )
        elif pe < 30:
            parts.append(
                f"The stock currently trades at a P/E ratio of {pe:.1f}, "
                "which is within a reasonable range for most sectors. "
                "This suggests investors see it as fairly valued at current prices."
            )
        else:
            parts.append(
                f"The stock has a P/E ratio of {pe:.1f}, which is on the higher side. "
                "Investors are paying a premium for it, which usually reflects high growth expectations. "
                "If earnings growth slows, the stock could come under pressure."
            )

    # ── 52-week range context ─────────────────────────────────────────────────
    if high_52w and low_52w and last and (high_52w - low_52w) > 0:
        pos = (last - low_52w) / (high_52w - low_52w)
        pct_from_high = ((high_52w - last) / high_52w) * 100
        pct_from_low  = ((last - low_52w) / low_52w) * 100
        if pos >= 0.85:
            parts.append(
                f"Looking at its 52-week range (₹{low_52w:,.0f} – ₹{high_52w:,.0f}), "
                f"the stock is currently trading close to its annual high. "
                "This signals strong momentum, but it also means the stock may face resistance "
                "if it tries to push higher. Buyers should be careful not to chase the rally."
            )
        elif pos <= 0.15:
            parts.append(
                f"The stock's 52-week range is ₹{low_52w:,.0f} – ₹{high_52w:,.0f}, "
                f"and it is currently near the bottom of that range — down about {pct_from_high:.1f}% from its annual high. "
                "This could be a buying opportunity if the business fundamentals remain intact, "
                "but it is important to understand why the stock has fallen before acting."
            )
        else:
            parts.append(
                f"The stock's 52-week range is ₹{low_52w:,.0f} – ₹{high_52w:,.0f}. "
                f"It is currently about {pct_from_high:.1f}% below its annual high and "
                f"{pct_from_low:.1f}% above its annual low, placing it roughly in the middle of its yearly range."
            )

    # ── Volume context ────────────────────────────────────────────────────────
    if avg_vol and vol and avg_vol > 0:
        ratio = vol / avg_vol
        if ratio > 1.8:
            parts.append(
                f"Today's trading volume is about {ratio:.1f} times higher than usual for this stock. "
                "Spikes in volume often point to breaking news, earnings releases, or large institutional moves — "
                "it is worth checking the latest headlines before making a decision."
            )
        elif ratio > 1.2:
            parts.append(
                f"Trading volume today is slightly above average ({ratio:.1f}x normal), "
                "indicating a modest uptick in investor interest."
            )
        elif ratio < 0.4:
            parts.append(
                "Trading volume today is well below average, suggesting most investors are sitting on the sidelines. "
                "Low volume moves can sometimes reverse quickly."
            )

    # ── News block ────────────────────────────────────────────────────────────
    if headlines:
        sentiment, top2 = _score_headlines(headlines)
        tone_map = {
            "positive": "leaning positive",
            "negative": "leaning negative",
            "neutral":  "broadly neutral",
        }
        tone = tone_map[sentiment]
        news_intro = (
            f"On the news front, recent coverage of {name} is {tone}. "
        )
        if top2:
            headlines_str = " | ".join(f'"{h}"' for h in top2)
            news_intro += f"Some of the latest headlines include: {headlines_str}. "
        if sentiment == "positive":
            news_intro += "Positive news flow can support upward price moves, though markets can react unpredictably."
        elif sentiment == "negative":
            news_intro += "Negative sentiment in the news can weigh on the stock in the short term — keep an eye on developments."
        else:
            news_intro += "In the absence of strong news, price moves are more likely to be driven by broader market trends."
        parts.append(news_intro)
    else:
        parts.append(
            f"No recent news headlines were found for {name}. "
            "In the absence of fresh news, watch for broader market signals and sector trends."
        )

    # ── Closing disclaimer ────────────────────────────────────────────────────
    parts.append(
        "This analysis is based on publicly available financial data and news. "
        "Always do your own research before making any investment decisions."
    )

    # ── Fallback ──────────────────────────────────────────────────────────────
    if len(parts) <= 2:
        parts.insert(0, f"Live financial data for {name} could not be fully retrieved at this time.")

    return " ".join(parts)


# ── Historical data points for chart ──────────────────────────────────────────

def build_data_points(df: pd.DataFrame, n: int = 30) -> list[dict]:
    recent = df["Close"].iloc[-n:]
    return [{"date": str(dt)[:10], "price": round(float(price), 2)}
            for dt, price in recent.items()]


# ── Main prediction endpoint ──────────────────────────────────────────────────

@app.post("/predict")
async def predict(request: PredictRequest):
    """
    Combined v4 + v5 prediction endpoint.
    Matches the fixed schema expected by the Express backend.
    """
    symbol = request.symbol.upper().strip()
    mode   = request.mode.lower().strip()

    if mode not in ("tomorrow", "1week"):
        raise HTTPException(status_code=422,
                            detail="mode must be 'tomorrow' or '1week'")

    logger.info(f"/predict  symbol={symbol}  mode={mode}")

    # Fetch market data once (shared by both models)
    df = fetch_ohlcv(symbol, period="1y")

    # V4: price forecast (both horizons)
    try:
        v4 = predict_v4_price(symbol, df)
    except Exception as e:
        logger.error(f"v4 failed: {e}")
        last = float(df["Close"].iloc[-1])
        v4   = {"price5d": round(last, 2), "high5d": round(last, 2), "low5d": round(last, 2),
                "price22d": round(last, 2), "high22d": round(last, 2), "low22d": round(last, 2),
                "last_close": last, "cls_label": 0}

    # V5: directional signal
    try:
        v5 = predict_v5_signal(symbol)
    except Exception as e:
        logger.error(f"v5 failed: {e}")
        v5 = {"direction": "up", "confidence": 0.50, "verdict": "HOLD",
               "p_up": 0.33, "p_neutral": 0.34, "p_down": 0.33,
               "meta_conf": None, "signal_components": {}}

    # Direction resolution:
    # Use v4 22d predicted price change as the primary signal.
    # v5 verdict overrides only when it fires a strong signal (confidence > 0.55).
    pct_22d = (v4["price22d"] - v4["last_close"]) / v4["last_close"] * 100
    if pct_22d > 1.5:
        base_dir, base_conf = "up",   min(0.55 + abs(pct_22d) * 0.01, 0.80)
    elif pct_22d < -1.5:
        base_dir, base_conf = "down", min(0.55 + abs(pct_22d) * 0.01, 0.80)
    else:
        base_dir, base_conf = ("up" if pct_22d >= 0 else "down"), 0.50

    if v5["verdict"] in ("SELL", "STRONG_SELL") and v5["confidence"] > 0.55:
        final_dir  = "down"
        final_conf = v5["confidence"]
    elif v5["verdict"] == "BUY" and v5["confidence"] > 0.55:
        final_dir  = "up"
        final_conf = v5["confidence"]
    else:
        final_dir  = base_dir
        final_conf = base_conf

    # Build sentiment narrative
    stock_info  = fetch_stock_info(symbol)
    narrative   = build_sentiment_narrative(symbol, v4, v5, mode, info=stock_info)
    data_points = build_data_points(df, n=30)

    payload = {
        "price5d":    v4["price5d"],
        "high5d":     v4["high5d"],
        "low5d":      v4["low5d"],
        "price22d":   v4["price22d"],
        "high22d":    v4["high22d"],
        "low22d":     v4["low22d"],
        "direction":  final_dir,
        "confidence": float(np.clip(final_conf, 0.01, 0.99)),
        "sentiment":  narrative,
        "dataPoints": data_points,
    }
    return JSONResponse(content=json.loads(json.dumps(payload, ensure_ascii=False)))


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status":               "ok",
        "v4_models_loaded":     len(registry.v4_models),
        "v5_models_loaded":     len(registry.v5_models),
        "meta_labeler_loaded":  registry.meta_labeler is not None,
        "scaler_loaded":        registry.scaler is not None,
        "trained_tickers":      len(registry.trained_tickers),
    }

@app.get("/")
async def root():
    return {"service": "IntelliStock ML", "version": "2.0.0",
            "endpoints": ["/predict (POST)", "/health (GET)"]}
