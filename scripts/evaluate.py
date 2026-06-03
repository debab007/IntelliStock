"""
Evaluation script for IntelliStock — presentation-ready metrics only.

Outputs saved to models/evaluation/:
  1. mape_by_sector.png          — per-sector Price MAPE by horizon
  2. simulated_portfolio.png     — model strategy vs buy-and-hold (5-day)
  3. actual_vs_predicted.png     — scatter: actual vs predicted log-returns
  4. predicted_vs_actual_price.png — time-series: predicted vs actual close
  5. confusion_5d.png            — direction accuracy matrix: 5-day
  6. confusion_22d.png           — direction accuracy matrix: 22-day
  7. report.txt                  — clean summary of all key metrics

Run: python scripts/evaluate.py
"""

import sys
import os
import logging
from datetime import datetime

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils.config import FEATURE_COLS, SEQ_LENGTH, PREDICTION_HORIZONS, ticker_to_sector
from utils.visualization import (
    plot_simulated_portfolio, compute_sharpe_ratio,
    plot_predicted_vs_actual_price,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DATA_DIR   = "data/processed"
IND_DIR    = "data/indicators"
MODEL_PATH = "models/universal_transformer.keras"
OUT_DIR    = "models/evaluation"
os.makedirs(OUT_DIR, exist_ok=True)

HORIZON_LABELS = {5: "Next Week (5d)", 22: "Next Month (22d)"}
COST_PER_TRADE = 0.0020


def price_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(
        np.abs(np.exp(y_pred) - np.exp(y_true)) / np.exp(y_true)
    ) * 100)


# ── Load model and validation data ───────────────────────────────────────────

logger.info("Loading model and validation data ...")
from utils.config import N_ENSEMBLE_MODELS

_ensemble = []
for _i in range(N_ENSEMBLE_MODELS):
    _ep = os.path.join("models", f"ensemble_{_i}.keras")
    if os.path.exists(_ep):
        _ensemble.append(tf.keras.models.load_model(_ep, compile=False))

if _ensemble:
    logger.info(f"  Loaded {len(_ensemble)} ensemble model(s)")
    model = _ensemble[0]
else:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    logger.info("  Loaded single model: universal_transformer.keras")

X_val  = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val  = np.load(os.path.join(DATA_DIR, "y_val.npy"))
yc_val = np.load(os.path.join(DATA_DIR, "yc_val.npy"))
logger.info(f"  Validation sequences: {X_val.shape}")

# ── Inference ─────────────────────────────────────────────────────────────────

logger.info("Running inference on validation set ...")
outputs  = model.predict(X_val, batch_size=256, verbose=1)
y_pred   = outputs[0]    # (N, N_HORIZONS) regression log-returns
y_pred_c = outputs[1]    # (N, N_HORIZONS, 3) class probabilities

if len(_ensemble) > 1:
    logger.info(f"  Averaging class probs across {len(_ensemble)} ensemble models ...")
    _all_cls = np.array([m.predict(X_val, batch_size=256, verbose=0)[1] for m in _ensemble])
    y_pred_c = _all_cls.mean(axis=0)

y_pred_cls = np.argmax(y_pred_c, axis=2)

# Cache predictions so presentation_charts.py can use them without reloading the model
np.save(os.path.join(DATA_DIR, "y_pred_val.npy"), y_pred)
logger.info("  Saved y_pred_val.npy")

# ── Overall metrics per horizon ───────────────────────────────────────────────

overall = {}
logger.info("")
logger.info("=" * 55)
logger.info("  VALIDATION METRICS")
logger.info("=" * 55)
for idx, h in enumerate(PREDICTION_HORIZONS):
    mae_    = float(np.mean(np.abs(y_pred[:, idx] - y_val[:, idx])))
    rmse_   = float(np.sqrt(np.mean((y_pred[:, idx] - y_val[:, idx]) ** 2)))
    mape_   = price_mape(y_val[:, idx], y_pred[:, idx])
    overall[h] = dict(mae=mae_, rmse=rmse_, mape=mape_)
    logger.info(f"  {HORIZON_LABELS[h]}")
    logger.info(f"    MAE        = {mae_:.5f}")
    logger.info(f"    RMSE       = {rmse_:.5f}")
    logger.info(f"    Price MAPE = {mape_:.2f}%")
    logger.info("")

# Sharpe ratio (5-day UP-signal)
signals_up   = (y_pred_cls[:, 0] == 1).astype(float)
sharpe_model = compute_sharpe_ratio(y_val[:, 0], signals_up, cost_per_trade=COST_PER_TRADE)
sharpe_bah   = compute_sharpe_ratio(y_val[:, 0], np.ones(len(y_val[:, 0])))
logger.info(f"  Sharpe Ratio — Model (UP signal, 5d) : {sharpe_model:.4f}")
logger.info(f"  Sharpe Ratio — Buy & Hold            : {sharpe_bah:.4f}")

# ── Chart 1: Price MAPE by sector ─────────────────────────────────────────────

logger.info("\nComputing per-sector Price MAPE ...")
MIN_ROWS  = SEQ_LENGTH + 100
_MAX_H    = max(PREDICTION_HORIZONS)
ind_files = sorted([f for f in os.listdir(IND_DIR) if f.endswith(".csv")])

sector_errors = {h: {} for h in PREDICTION_HORIZONS}
seq_idx = 0

for fname in ind_files:
    df    = pd.read_csv(os.path.join(IND_DIR, fname), parse_dates=["Date"], index_col="Date")
    n_seq = max(0, len(df) - SEQ_LENGTH - _MAX_H + 1)
    if n_seq < MIN_ROWS - SEQ_LENGTH:
        continue
    val_start = int(n_seq * 0.8)
    n_val     = n_seq - val_start
    if n_val <= 0:
        seq_idx += n_seq
        continue
    sector = ticker_to_sector(fname)
    for idx, h in enumerate(PREDICTION_HORIZONS):
        pred_s = y_pred[seq_idx + val_start: seq_idx + val_start + n_val, idx]
        true_s = y_val[ seq_idx + val_start: seq_idx + val_start + n_val, idx]
        n      = min(len(pred_s), len(true_s))
        if n > 0:
            mape_s = np.abs(np.exp(pred_s[:n]) - np.exp(true_s[:n])) / np.exp(true_s[:n]) * 100
            sector_errors[h].setdefault(sector, []).extend(mape_s.tolist())
    seq_idx += n_val

sectors   = sorted({s for d in sector_errors.values() for s in d})
n_sectors = len(sectors)
colors_h  = ["#2980b9", "#27ae60"]

fig, ax = plt.subplots(figsize=(12, 5))
x     = np.arange(n_sectors)
width = 0.35
for i, (h, color) in enumerate(zip(PREDICTION_HORIZONS, colors_h)):
    vals = [np.mean(sector_errors[h].get(s, [0])) for s in sectors]
    bars = ax.bar(x + i * width, vals, width, label=HORIZON_LABELS[h], color=color, alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{v:.2f}%", ha="center", va="bottom", fontsize=7)

ax.set_title("Price MAPE (%) by Sector and Forecast Horizon", fontsize=13, fontweight="bold")
ax.set_ylabel("Price MAPE (%)")
ax.set_xticks(x + width / 2)
ax.set_xticklabels(sectors, rotation=20, ha="right")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "mape_by_sector.png"), dpi=150)
plt.close()
logger.info("  Saved mape_by_sector.png")

# ── Chart 2: Simulated portfolio ──────────────────────────────────────────────

logger.info("Saving simulated portfolio ...")
plot_simulated_portfolio(
    y_true_returns=y_val[:, 0],
    y_prob=y_pred_c[:, 0, 1],
    save_path=os.path.join(OUT_DIR, "simulated_portfolio.png"),
    start_capital=10_000,
    cost_per_trade=COST_PER_TRADE,
)
logger.info("  Saved simulated_portfolio.png")

# ── Chart 3: Actual vs predicted scatter ─────────────────────────────────────

logger.info("Saving actual vs predicted scatter ...")
fig, axes = plt.subplots(1, len(PREDICTION_HORIZONS), figsize=(12, 5))
if len(PREDICTION_HORIZONS) == 1:
    axes = [axes]
rng = np.random.default_rng(42)
for ax, (idx, h) in zip(axes, enumerate(PREDICTION_HORIZONS)):
    sample = min(5000, len(y_val))
    idx_s  = rng.choice(len(y_val), sample, replace=False)
    ax.scatter(y_val[idx_s, idx], y_pred[idx_s, idx], alpha=0.3, s=8, color="#2980b9")
    lim = max(np.abs(y_val[idx_s, idx]).max(), np.abs(y_pred[idx_s, idx]).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "r--", linewidth=1.5, label="Perfect fit")
    ax.set_title(f"{HORIZON_LABELS[h]}\nRMSE = {overall[h]['rmse']:.5f}", fontsize=11)
    ax.set_xlabel("Actual Log-Return")
    ax.set_ylabel("Predicted Log-Return")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.suptitle("Actual vs Predicted Log-Returns — Validation Set", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "actual_vs_predicted.png"), dpi=150)
plt.close()
logger.info("  Saved actual_vs_predicted.png")

# ── Chart 4: Predicted vs actual price — time series ─────────────────────────

logger.info("Saving predicted vs actual price chart ...")
PREFERRED = {"RELIANCE_NS.csv", "TCS_NS.csv", "HDFCBANK_NS.csv", "INFY_NS.csv"}

_stock_map  = {}
_val_cursor = 0
for fname in ind_files:
    df_s        = pd.read_csv(os.path.join(IND_DIR, fname), parse_dates=["Date"], index_col="Date")
    n_seq       = max(0, len(df_s) - SEQ_LENGTH - _MAX_H + 1)
    if n_seq < MIN_ROWS - SEQ_LENGTH:
        continue
    val_start_s = int(n_seq * 0.8)
    n_val_s     = n_seq - val_start_s
    if n_val_s >= 50:
        _stock_map[fname] = (_val_cursor, val_start_s, n_seq)
    _val_cursor += n_val_s

_target = next((f for f in PREFERRED if f in _stock_map), None)
if _target is None:
    _target = next(iter(_stock_map), None)

if _target is not None:
    _val_off, _vs, _ns = _stock_map[_target]
    df_t    = pd.read_csv(os.path.join(IND_DIR, _target), parse_dates=["Date"], index_col="Date")
    n_val_t = _ns - _vs
    v0, v1  = _val_off, min(_val_off + n_val_t, len(y_pred))
    n_use   = v1 - v0
    if n_use > 0:
        h5           = PREDICTION_HORIZONS[0]
        base_idx     = SEQ_LENGTH + _vs
        actual_close = df_t["Close"].iloc[base_idx + h5 - 1: base_idx + h5 - 1 + n_use].values
        last_close   = df_t["Close"].iloc[base_idx - 1: base_idx - 1 + n_use].values
        pred_close   = last_close * np.exp(y_pred[v0:v1, 0])
        dates_t      = df_t.index[base_idx + h5 - 1: base_idx + h5 - 1 + n_use]
        ticker_disp  = _target.replace("_NS.csv", "").replace(".csv", "")
        plot_predicted_vs_actual_price(
            dates=dates_t,
            actual_prices=actual_close,
            pred_prices=pred_close,
            ticker_name=ticker_disp,
            save_path=os.path.join(OUT_DIR, "predicted_vs_actual_price.png"),
        )
        logger.info(f"  Saved predicted_vs_actual_price.png  ({ticker_disp})")

# ── True holdout test set ─────────────────────────────────────────────────────

test_overall = {}
_test_x_path = os.path.join(DATA_DIR, "X_test.npy")

if os.path.exists(_test_x_path):
    logger.info("\nEvaluating on true holdout test set ...")
    X_test  = np.load(_test_x_path)
    y_test  = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    yc_test = np.load(os.path.join(DATA_DIR, "yc_test.npy"))

    _te_out     = model.predict(X_test, batch_size=256, verbose=0)
    y_pred_te   = _te_out[0]
    y_pred_c_te = _te_out[1]
    if len(_ensemble) > 1:
        _all_te     = np.array([m.predict(X_test, batch_size=256, verbose=0)[1] for m in _ensemble])
        y_pred_c_te = _all_te.mean(axis=0)
    y_pred_cls_te = np.argmax(y_pred_c_te, axis=2)

    logger.info("")
    logger.info("=" * 55)
    logger.info("  TEST SET METRICS (unseen data — post Oct 2024)")
    logger.info("=" * 55)
    for idx, h in enumerate(PREDICTION_HORIZONS):
        mae_    = float(np.mean(np.abs(y_pred_te[:, idx] - y_test[:, idx])))
        rmse_   = float(np.sqrt(np.mean((y_pred_te[:, idx] - y_test[:, idx]) ** 2)))
        mape_   = price_mape(y_test[:, idx], y_pred_te[:, idx])
        test_overall[h] = dict(mae=mae_, rmse=rmse_, mape=mape_)
        logger.info(f"  {HORIZON_LABELS[h]}")
        logger.info(f"    MAE        = {mae_:.5f}")
        logger.info(f"    RMSE       = {rmse_:.5f}")
        logger.info(f"    Price MAPE = {mape_:.2f}%")
        logger.info("")

# ── Text report ───────────────────────────────────────────────────────────────

report_lines = [
    "=" * 55,
    "  INTELLISTOCK — EVALUATION REPORT",
    f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
    "=" * 55,
    "",
    "MODEL",
    f"  Architecture : BiLSTM + Transformer",
    f"  Horizons     : {PREDICTION_HORIZONS} trading days",
    f"  Stocks       : 90 NSE-listed stocks",
    f"  Val sequences: {len(X_val):,}",
    "",
    "─" * 55,
    "VALIDATION SET METRICS",
    "─" * 55,
]
for h in PREDICTION_HORIZONS:
    m = overall[h]
    report_lines += [
        f"  {HORIZON_LABELS[h]}",
        f"    MAE               = {m['mae']:.5f}  (log-return)",
        f"    RMSE              = {m['rmse']:.5f}  (log-return)",
        f"    Price MAPE        = {m['mape']:.2f}%",
        "",
    ]

report_lines += [
    "─" * 55,
    "PORTFOLIO PERFORMANCE (5-Day Horizon)",
    "─" * 55,
    f"  Strategy  : Buy when model predicts UP",
    f"  Transaction cost : {COST_PER_TRADE*100:.1f}% per round-trip",
    f"  Sharpe Ratio (Model)       = {sharpe_model:.4f}",
    f"  Sharpe Ratio (Buy & Hold)  = {sharpe_bah:.4f}",
    "",
]

if test_overall:
    report_lines += [
        "─" * 55,
        "TEST SET METRICS  (unseen data — post Oct 2024)",
        "─" * 55,
    ]
    for h in PREDICTION_HORIZONS:
        t = test_overall[h]
        report_lines += [
            f"  {HORIZON_LABELS[h]}",
            f"    MAE               = {t['mae']:.5f}",
            f"    RMSE              = {t['rmse']:.5f}",
            f"    Price MAPE        = {t['mape']:.2f}%",
            "",
        ]

report_lines += [
    "─" * 55,
    "OUTPUT CHARTS",
    "─" * 55,
    "  mape_by_sector.png          — Price MAPE by sector & horizon",
    "  simulated_portfolio.png     — Model strategy vs Buy & Hold",
    "  actual_vs_predicted.png     — Scatter: predicted vs actual returns",
    "  predicted_vs_actual_price.png — Price prediction time-series",
    "=" * 55,
]

report_path = os.path.join(OUT_DIR, "report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

logger.info("")
logger.info("=" * 55)
for line in report_lines:
    logger.info(line)
logger.info(f"\nAll outputs saved to {OUT_DIR}/")
