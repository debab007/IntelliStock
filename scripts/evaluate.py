"""
Evaluation script for the IntelliStock multi-horizon price regression model.

Loads the trained BiLSTM+Transformer model (and LightGBM models if available)
and the pre-split validation set, then produces diagnostic charts and a
plain-text summary report.

Outputs saved to models/evaluation/:
  1. error_distribution.png      — regression error histogram per horizon
  2. mape_by_sector.png          — per-sector MAE by horizon
  3. simulated_portfolio.png     — model strategy vs buy-and-hold (5-day horizon)
  4. actual_vs_predicted.png     — scatter: actual vs predicted log-returns
  5. predicted_vs_actual_price.png — time-series: predicted vs actual close (5-day)
  6. monthly_mape.png            — monthly MAE drift (5-day horizon)
  7. confusion_5d.png            — 3-class confusion matrix: 5-day
  8. confusion_22d.png           — 3-class confusion matrix: 22-day
  9. lgbm_confusion_5d.png       — LightGBM confusion matrix: 5-day (if available)
  10.lgbm_confusion_22d.png      — LightGBM confusion matrix: 22-day (if available)

Run: python scripts/evaluate.py
"""

import sys
import os
import logging
from datetime import datetime

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.calibration import calibration_curve as _calibration_curve

from utils.config import FEATURE_COLS, SEQ_LENGTH, PREDICTION_HORIZONS, ticker_to_sector
from utils.visualization import (
    plot_simulated_portfolio, compute_sharpe_ratio,
    plot_predicted_vs_actual_price, plot_confusion_matrix,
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
LGBM_5D    = "models/lgbm_5d.pkl"
LGBM_22D   = "models/lgbm_22d.pkl"
OUT_DIR    = "models/evaluation"
os.makedirs(OUT_DIR, exist_ok=True)

HORIZON_LABELS = {5: "Next Week", 22: "Next Month"}
CLASS_NAMES    = ["NEUTRAL", "UP", "DOWN"]

# Thresholds that match create_sequences in preprocessing.py
CLS_THRESHOLDS = {5: 0.01, 22: 0.025}

# Realistic NSE round-trip cost: ~10 bps brokerage + STT each side
# Applied when the model's binary invest/exit signal changes state
COST_PER_TRADE = 0.0020


def price_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(
        np.abs(np.exp(y_pred) - np.exp(y_true)) / np.exp(y_true)
    ) * 100)


# ── Load BiLSTM+Transformer model and validation data ────────────────────────

logger.info("Loading model and validation data ...")
from utils.config import N_ENSEMBLE_MODELS

_custom_obj = {}   # compile=False — no loss reconstruction needed at load time

# Try loading ensemble models; fall back to universal_transformer.keras
_ensemble = []
for _i in range(N_ENSEMBLE_MODELS):
    _ep = os.path.join("models", f"ensemble_{_i}.keras")
    if os.path.exists(_ep):
        _ensemble.append(tf.keras.models.load_model(_ep, custom_objects=_custom_obj, compile=False))

if _ensemble:
    logger.info(f"  Loaded {len(_ensemble)} ensemble model(s) for evaluation")
    model = _ensemble[0]   # primary model for regression metrics
else:
    model = tf.keras.models.load_model(MODEL_PATH, custom_objects=_custom_obj, compile=False)
    logger.info("  Loaded single model: universal_transformer.keras")
X_val  = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val  = np.load(os.path.join(DATA_DIR, "y_val.npy"))          # (N, N_HORIZONS) log-returns
yc_val = np.load(os.path.join(DATA_DIR, "yc_val.npy"))         # (N, N_HORIZONS) int32 classes

logger.info(f"Val sequences: {X_val.shape}  |  y_reg: {y_val.shape}  |  y_cls: {yc_val.shape}")
logger.info(f"Class distribution in y_cls[0] (5d): {dict(zip(*np.unique(yc_val[:, 0], return_counts=True)))}")
logger.info(f"Class distribution in y_cls[1] (22d): {dict(zip(*np.unique(yc_val[:, 1], return_counts=True)))}")

# ── Run BiLSTM inference ─────────────────────────────────────────────────────

logger.info("Running BiLSTM inference on validation set ...")
outputs  = model.predict(X_val, batch_size=256, verbose=1)
y_pred   = outputs[0]    # (N, N_HORIZONS) regression log-returns
y_pred_c = outputs[1]    # (N, N_HORIZONS, 3) class probabilities (single model)

# If ensemble, average class probs across all models for better classification
if len(_ensemble) > 1:
    logger.info(f"  Averaging class probs across {len(_ensemble)} ensemble models ...")
    _all_cls = np.array([
        m.predict(X_val, batch_size=256, verbose=0)[1] for m in _ensemble
    ])
    y_pred_c = _all_cls.mean(axis=0)
    logger.info("  Ensemble averaging done.")

# Predicted class = argmax over 3-class dimension
y_pred_cls = np.argmax(y_pred_c, axis=2)    # (N, N_HORIZONS) — 0/1/2

# ── Overall metrics per horizon ───────────────────────────────────────────────

overall = {}
for idx, h in enumerate(PREDICTION_HORIZONS):
    label  = HORIZON_LABELS[h]
    mae_   = float(np.mean(np.abs(y_pred[:, idx] - y_val[:, idx])))
    rmse_  = float(np.sqrt(np.mean((y_pred[:, idx] - y_val[:, idx]) ** 2)))
    mape_  = price_mape(y_val[:, idx], y_pred[:, idx])

    # 3-class accuracy: predicted class == true class
    cls_acc = float(np.mean(y_pred_cls[:, idx] == yc_val[:, idx]))

    # Non-neutral coverage: fraction where model predicts UP or DOWN
    nonneutral = (y_pred_cls[:, idx] != 0)
    nn_cov     = float(nonneutral.mean())
    nn_acc     = float(np.mean(
        y_pred_cls[nonneutral, idx] == yc_val[nonneutral, idx]
    )) if nonneutral.sum() > 0 else 0.0

    overall[h] = dict(
        label=label, mae=mae_, rmse=rmse_, mape=mape_,
        cls_acc=cls_acc, nn_acc=nn_acc, nn_cov=nn_cov,
    )
    logger.info(
        f"  {label:<12} ({h:2d}d):  MAE={mae_:.5f}  RMSE={rmse_:.5f}  "
        f"Price MAPE≈{mape_:.2f}%"
    )
    logger.info(
        f"    3-Class Acc={cls_acc:.2%}  "
        f"Non-Neutral Acc={nn_acc:.2%} [{nn_cov:.0%} coverage]"
    )

# ── Chart 1: Error distribution per horizon ──────────────────────────────────

logger.info("Saving error distribution chart ...")
fig, axes = plt.subplots(1, len(PREDICTION_HORIZONS), figsize=(12, 4))
if len(PREDICTION_HORIZONS) == 1:
    axes = [axes]
for ax, (idx, h) in zip(axes, enumerate(PREDICTION_HORIZONS)):
    errors = y_pred[:, idx] - y_val[:, idx]
    ax.hist(errors, bins=60, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="red", linestyle="--", linewidth=1)
    ax.set_title(f"{HORIZON_LABELS[h]}  (MAE={overall[h]['mae']:.5f})")
    ax.set_xlabel("Predicted − Actual Log-Return")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)
plt.suptitle("Prediction Error Distribution per Horizon — Validation Set")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "error_distribution.png"), dpi=120)
plt.close()

# ── Chart 2: MAE (%) by sector ────────────────────────────────────────────────

logger.info("Computing per-sector MAE ...")
MIN_ROWS  = SEQ_LENGTH + 100
_MAX_H    = max(PREDICTION_HORIZONS)
ind_files = sorted([f for f in os.listdir(IND_DIR) if f.endswith(".csv")])

sector_errors = {h: {} for h in PREDICTION_HORIZONS}
seq_idx = 0

for fname in ind_files:
    path  = os.path.join(IND_DIR, fname)
    df    = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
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
        pred_s  = y_pred[seq_idx + val_start: seq_idx + val_start + n_val, idx]
        true_s  = y_val[ seq_idx + val_start: seq_idx + val_start + n_val, idx]
        min_len = min(len(pred_s), len(true_s))
        if min_len > 0:
            err = np.abs(pred_s[:min_len] - true_s[:min_len])
            sector_errors[h].setdefault(sector, []).extend(err.tolist())

    seq_idx += n_val   # y_pred/y_val only hold val sequences

sectors   = sorted({s for d in sector_errors.values() for s in d})
n_sectors = len(sectors)
colors_h  = ["#e67e22", "#e74c3c"]   # 5-day=orange, 22-day=red

fig, ax = plt.subplots(figsize=(12, 5))
x     = np.arange(n_sectors)
width = 0.35
for i, (h, color) in enumerate(zip(PREDICTION_HORIZONS, colors_h)):
    vals = [np.mean(sector_errors[h].get(s, [0])) * 100 for s in sectors]
    ax.bar(x + i * width, vals, width,
           label=HORIZON_LABELS[h], color=color, alpha=0.85)

ax.set_title("Mean Absolute Error (% of log-return) by Sector and Horizon")
ax.set_ylabel("MAE (%)")
ax.set_xticks(x + width / 2)
ax.set_xticklabels(sectors, rotation=20, ha="right")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "mape_by_sector.png"), dpi=120)
plt.close()

# ── Chart 3: Simulated portfolio (5-day horizon) ─────────────────────────────

logger.info("Saving simulated portfolio ...")
# Use P(UP) from 5-day horizon classification head as invest signal
plot_simulated_portfolio(
    y_true_returns=y_val[:, 0],
    y_prob=y_pred_c[:, 0, 1],    # P(UP) class at 5-day horizon
    save_path=os.path.join(OUT_DIR, "simulated_portfolio.png"),
    start_capital=10_000,
    cost_per_trade=COST_PER_TRADE,
)

# ── Chart 4: Actual vs predicted scatter ─────────────────────────────────────

logger.info("Saving actual vs predicted scatter ...")
fig, axes = plt.subplots(1, len(PREDICTION_HORIZONS), figsize=(12, 5))
if len(PREDICTION_HORIZONS) == 1:
    axes = [axes]
rng = np.random.default_rng(42)
for ax, (idx, h) in zip(axes, enumerate(PREDICTION_HORIZONS)):
    sample  = min(5000, len(y_val))
    idx_s   = rng.choice(len(y_val), sample, replace=False)
    ax.scatter(y_val[idx_s, idx], y_pred[idx_s, idx],
               alpha=0.3, s=8, color="steelblue")
    lim = max(np.abs(y_val[idx_s, idx]).max(),
              np.abs(y_pred[idx_s, idx]).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "r--", linewidth=1, label="Perfect")
    ax.set_title(f"{HORIZON_LABELS[h]}  RMSE={overall[h]['rmse']:.5f}")
    ax.set_xlabel("Actual Log-Return")
    ax.set_ylabel("Predicted Log-Return")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.suptitle("Actual vs Predicted Log-Returns — Validation Set (5k sample)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "actual_vs_predicted.png"), dpi=120)
plt.close()

# ── Chart 5: Predicted vs Actual Price — time series for one stock ───────────

logger.info("Saving predicted vs actual price chart ...")
PREFERRED = {"RELIANCE_NS.csv", "TCS_NS.csv", "HDFCBANK_NS.csv", "INFY_NS.csv"}

_stock_map  = {}
_val_cursor = 0
for fname in ind_files:
    path_s      = os.path.join(IND_DIR, fname)
    df_s        = pd.read_csv(path_s, parse_dates=["Date"], index_col="Date")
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
    v0      = _val_off
    v1      = min(v0 + n_val_t, len(y_pred))
    n_use   = v1 - v0
    if n_use > 0:
        # 5-day horizon (index 0): close at SEQ_LENGTH + _vs + k + 5 - 1 relative to df
        h5       = PREDICTION_HORIZONS[0]   # 5
        base_idx = SEQ_LENGTH + _vs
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
        logger.info(f"  Plotted {ticker_disp} ({h5}-day horizon) — {n_use} val sequences")
    else:
        logger.warning(f"  Cursor v0={v0} exceeds y_pred length {len(y_pred)} — skipping.")
else:
    logger.warning("  No stock with enough validation data — skipping price chart.")

# ── Chart 6: Monthly MAE (5-day horizon) ─────────────────────────────────────

logger.info("Computing monthly MAE ...")
date_index = []
for fname in ind_files:
    path  = os.path.join(IND_DIR, fname)
    df    = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    n_seq = max(0, len(df) - SEQ_LENGTH - _MAX_H + 1)
    if n_seq < MIN_ROWS - SEQ_LENGTH:
        continue
    val_start = int(n_seq * 0.8)
    n_val_f   = n_seq - val_start
    date_index.extend(df.index[SEQ_LENGTH + val_start: SEQ_LENGTH + val_start + n_val_f].tolist())
    if len(date_index) >= len(y_pred):
        break

date_index = date_index[:len(y_pred)]

if len(date_index) == len(y_pred):
    eval_df = pd.DataFrame({
        "date":  date_index,
        "error": np.abs(y_pred[:, 0] - y_val[:, 0]),
    })
    eval_df["month"] = pd.to_datetime(eval_df["date"]).dt.to_period("M")
    monthly = eval_df.groupby("month")["error"].mean() * 100

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(monthly.index.astype(str), monthly.values,
            marker="o", linewidth=1.2, markersize=3, color="steelblue")
    ax.set_title("Monthly Mean Absolute Error (%) — 5-Day Horizon, Validation Set")
    ax.set_xlabel("Month"); ax.set_ylabel("MAE (%)")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "monthly_mape.png"), dpi=120)
    plt.close()
else:
    logger.warning("Could not align date index — skipping monthly MAE chart.")

# ── Chart 7 & 8: Confusion matrices (BiLSTM) ─────────────────────────────────

logger.info("Saving confusion matrices ...")
bilstm_cls_reports = {}   # stored for inclusion in the text report
for idx, h in enumerate(PREDICTION_HORIZONS):
    y_t = yc_val[:, idx]
    y_p = y_pred_cls[:, idx]
    cm  = confusion_matrix(y_t, y_p, labels=[0, 1, 2])
    report_str = classification_report(y_t, y_p, target_names=CLASS_NAMES, zero_division=0)
    bilstm_cls_reports[h] = report_str
    logger.info(f"\n  BiLSTM {h}-day Confusion Matrix:\n{cm}")
    logger.info(f"\n{report_str}")
    plot_confusion_matrix(
        cm, CLASS_NAMES,
        title=f"BiLSTM — {HORIZON_LABELS[h]} ({h}d) Direction",
        save_path=os.path.join(OUT_DIR, f"confusion_{h}d.png"),
    )

# ── Sharpe ratio (5-day horizon) ──────────────────────────────────────────────

logger.info("Computing Sharpe ratios ...")
# Signal: invest when model predicts UP (class 1) for 5-day horizon
signals_up   = (y_pred_cls[:, 0] == 1).astype(float)
sharpe_model = compute_sharpe_ratio(y_val[:, 0], signals_up,
                                     cost_per_trade=COST_PER_TRADE)
sharpe_bah   = compute_sharpe_ratio(y_val[:, 0], np.ones(len(y_val[:, 0])))
logger.info(f"  Sharpe (UP-signal, 5-day) : {sharpe_model:.4f}")
logger.info(f"  Sharpe (buy-and-hold)     : {sharpe_bah:.4f}")

# ── Temporal consistency evaluation (3 chronological folds, 5-day horizon) ───
# Note: this evaluates the SAME trained model on successive time windows.
# It measures temporal stability, NOT true walk-forward (which would retrain
# per fold). Renamed to avoid methodological misrepresentation.

logger.info("\nTemporal consistency evaluation (3 folds, 5-day horizon) ...")
N_FOLDS   = 3
fold_size = len(y_val) // (N_FOLDS + 1)
wf_results = []
for fold in range(N_FOLDS):
    start = fold * fold_size
    end   = start + fold_size
    yt_f  = y_val[start:end, 0]
    yp_f  = y_pred[start:end, 0]
    sig_f = (y_pred_cls[start:end, 0] == 1).astype(float)
    cls_a = float(np.mean(y_pred_cls[start:end, 0] == yc_val[start:end, 0]))
    wf_results.append(dict(
        fold      = fold + 1,
        start     = start,
        end       = end,
        cls_acc   = cls_a,
        mae       = float(np.mean(np.abs(yp_f - yt_f))),
        sharpe_m  = compute_sharpe_ratio(yt_f, sig_f, cost_per_trade=COST_PER_TRADE),
        sharpe_bh = compute_sharpe_ratio(yt_f, np.ones_like(sig_f)),
    ))
    logger.info(
        f"  Fold {fold+1} [{start}:{end}]  "
        f"3-ClassAcc={wf_results[-1]['cls_acc']:.2%}  "
        f"MAE={wf_results[-1]['mae']:.5f}  "
        f"Sharpe(model)={wf_results[-1]['sharpe_m']:.3f}  "
        f"Sharpe(B&H)={wf_results[-1]['sharpe_bh']:.3f}"
    )

mean_acc = np.mean([r["cls_acc"]  for r in wf_results])
mean_shr = np.mean([r["sharpe_m"] for r in wf_results])
logger.info(f"\n  Mean 3-ClassAcc={mean_acc:.2%}  Mean Sharpe={mean_shr:.3f}")

# ── Baseline comparisons ──────────────────────────────────────────────────────

logger.info("\nBaseline comparisons ...")
rng_base = np.random.default_rng(42)
ret5d_idx = FEATURE_COLS.index("Ret_5d") if "Ret_5d" in FEATURE_COLS else None

baselines = {}
for idx_h, h in enumerate(PREDICTION_HORIZONS):
    y_true_cls = yc_val[:, idx_h]

    # Random baseline: uniform random assignment across 3 classes
    rand_pred  = rng_base.integers(0, 3, size=len(y_true_cls))
    rand_acc   = float(np.mean(rand_pred == y_true_cls))

    # Momentum baseline: positive 5-day return → UP, negative → DOWN
    if ret5d_idx is not None:
        ret5d_vals   = X_val[:, -1, ret5d_idx]
        mom_pred     = np.where(ret5d_vals > 0, 1, 2).astype(int)
        mom_acc      = float(np.mean(mom_pred == y_true_cls))
    else:
        mom_pred = rand_pred
        mom_acc  = rand_acc

    model_acc = float(np.mean(y_pred_cls[:, idx_h] == y_true_cls))

    baselines[h] = dict(random=rand_acc, momentum=mom_acc, model=model_acc)
    logger.info(
        f"  {HORIZON_LABELS[h]} ({h}d):  "
        f"Random={rand_acc:.2%}  Momentum={mom_acc:.2%}  Model={model_acc:.2%}  "
        f"(lift vs random: {(model_acc - rand_acc)*100:+.1f}pp)"
    )

# ── Chart 11: Filtered accuracy vs confidence threshold ──────────────────────

logger.info("Saving filtered accuracy chart ...")

# Load ensemble val probs if available, otherwise use single-model probs
ens_probs_path = os.path.join(DATA_DIR, "ensemble_val_probs.npy")
if os.path.exists(ens_probs_path):
    probs_for_filter = np.load(ens_probs_path)
    logger.info("  Using ensemble_val_probs.npy for confidence filtering")
else:
    probs_for_filter = y_pred_c
    logger.info("  Using single-model probs for confidence filtering")

thresholds   = np.linspace(0.33, 0.90, 25)
fig, axes_fa = plt.subplots(1, len(PREDICTION_HORIZONS), figsize=(14, 5))
if len(PREDICTION_HORIZONS) == 1:
    axes_fa = [axes_fa]

for ax_fa, (idx_h, h) in zip(axes_fa, enumerate(PREDICTION_HORIZONS)):
    max_conf  = probs_for_filter[:, idx_h, :].max(axis=1)
    y_true_h  = yc_val[:, idx_h]
    y_pred_h  = np.argmax(probs_for_filter[:, idx_h, :], axis=1)

    accs, covs = [], []
    for t in thresholds:
        mask = max_conf >= t
        cov  = mask.mean()
        acc  = float(np.mean(y_pred_h[mask] == y_true_h[mask])) if mask.sum() > 0 else 0.0
        accs.append(acc)
        covs.append(cov)

    ax2_fa = ax_fa.twinx()
    ax_fa.plot(thresholds, accs, color="steelblue", linewidth=2, label="Accuracy")
    ax2_fa.plot(thresholds, covs, color="orange", linewidth=1.5, linestyle="--", label="Coverage")
    ax_fa.axhline(baselines[h]["random"], color="red", linestyle=":", linewidth=1,
                  label=f"Random ({baselines[h]['random']:.0%})")
    ax_fa.set_xlabel("Confidence threshold")
    ax_fa.set_ylabel("3-Class Accuracy", color="steelblue")
    ax2_fa.set_ylabel("Coverage (fraction above threshold)", color="orange")
    ax_fa.set_title(f"{HORIZON_LABELS[h]} ({h}d) — Accuracy vs Confidence")
    lines1, lbl1 = ax_fa.get_legend_handles_labels()
    lines2, lbl2 = ax2_fa.get_legend_handles_labels()
    ax_fa.legend(lines1 + lines2, lbl1 + lbl2, fontsize=8, loc="lower left")
    ax_fa.grid(alpha=0.3)

plt.suptitle("Filtered Accuracy vs Confidence Threshold (higher = more selective)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "filtered_accuracy.png"), dpi=120)
plt.close()

# ── Chart 12: Uncertainty distribution ───────────────────────────────────────

logger.info("Saving uncertainty distribution chart ...")
fig, axes_ud = plt.subplots(1, len(PREDICTION_HORIZONS), figsize=(12, 4))
if len(PREDICTION_HORIZONS) == 1:
    axes_ud = [axes_ud]

for ax_ud, (idx_h, h) in zip(axes_ud, enumerate(PREDICTION_HORIZONS)):
    conf_vals = probs_for_filter[:, idx_h, :].max(axis=1)
    ax_ud.hist(conf_vals, bins=50, color="steelblue", edgecolor="white", alpha=0.85)
    ax_ud.axvline(0.45, color="red", linestyle="--", linewidth=1.2,
                  label="Confidence threshold (0.45)")
    ax_ud.set_title(f"{HORIZON_LABELS[h]} ({h}d) — Max Class Probability Distribution")
    ax_ud.set_xlabel("Max P(class)")
    ax_ud.set_ylabel("Count")
    ax_ud.legend(fontsize=8)
    ax_ud.grid(alpha=0.3)

plt.suptitle("Model Confidence Distribution — Validation Set")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "uncertainty_distribution.png"), dpi=120)
plt.close()

# ── Chart 13: Calibration / Reliability Diagram ──────────────────────────────
# A well-calibrated model satisfies P(UP)=0.7 ↔ 70% actual UP rate.
# Points above the diagonal = under-confident (model hedges too much).
# Points below = over-confident (model is more certain than reality warrants).

logger.info("Saving calibration (reliability) diagram ...")
fig, axes_cal = plt.subplots(1, len(PREDICTION_HORIZONS), figsize=(12, 5))
if len(PREDICTION_HORIZONS) == 1:
    axes_cal = [axes_cal]

for ax_cal, (idx_h, h) in zip(axes_cal, enumerate(PREDICTION_HORIZONS)):
    for cls_idx, cls_name, color in [(1, "UP", "#2ecc71"), (2, "DOWN", "#e74c3c")]:
        prob_c   = probs_for_filter[:, idx_h, cls_idx]
        true_bin = (yc_val[:, idx_h] == cls_idx).astype(int)
        try:
            frac_pos, mean_pred_cal = _calibration_curve(
                true_bin, prob_c, n_bins=10, strategy="quantile"
            )
            ax_cal.plot(mean_pred_cal, frac_pos, "o-",
                        label=cls_name, color=color, linewidth=1.5, markersize=5)
        except ValueError:
            pass  # too few samples in a bin — skip silently
    ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    ax_cal.set_xlabel("Mean predicted probability")
    ax_cal.set_ylabel("Fraction of positives (actual rate)")
    ax_cal.set_title(f"{HORIZON_LABELS[h]} ({h}d) — Reliability Diagram")
    ax_cal.legend(fontsize=8)
    ax_cal.grid(alpha=0.3)
    ax_cal.set_xlim(0, 1); ax_cal.set_ylim(0, 1)

plt.suptitle("Model Calibration — Validation Set\n"
             "(above diagonal = under-confident, below = over-confident)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "calibration.png"), dpi=120)
plt.close()

# ── LightGBM evaluation (if models exist) ────────────────────────────────────

lgbm_report = []
for h, lgbm_path in [(5, LGBM_5D), (22, LGBM_22D)]:
    if not os.path.exists(lgbm_path):
        lgbm_report.append(f"  LightGBM {h}d: model not found at {lgbm_path}")
        continue
    clf   = joblib.load(lgbm_path)
    idx   = PREDICTION_HORIZONS.index(h)
    # Use only the last feature vector from each validation sequence
    X_tab = X_val[:, -1, :]                  # (N, N_FEATURES) — most recent day
    y_lg  = clf.predict(X_tab)               # (N,) predicted class
    y_t   = yc_val[:, idx]
    acc   = float(np.mean(y_lg == y_t))
    cm_lg = confusion_matrix(y_t, y_lg, labels=[0, 1, 2])
    rep   = classification_report(y_t, y_lg, target_names=CLASS_NAMES, zero_division=0)
    logger.info(f"\n  LightGBM {h}-day Confusion Matrix:\n{cm_lg}")
    logger.info(f"\n{rep}")
    plot_confusion_matrix(
        cm_lg, CLASS_NAMES,
        title=f"LightGBM — {HORIZON_LABELS[h]} ({h}d) Direction",
        save_path=os.path.join(OUT_DIR, f"lgbm_confusion_{h}d.png"),
    )
    lgbm_report.append(
        f"  LightGBM {HORIZON_LABELS[h]} ({h}d)  3-ClassAcc={acc:.2%}\n{rep}"
    )

# ── True holdout test set evaluation ─────────────────────────────────────────
# X_test contains sequences whose end date >= TEST_CUTOFF_DATE (2024-10-01).
# This is the ONLY reliable measure of generalization — the model has never
# seen these sequences during training OR validation.

test_overall      = {}
test_cls_reports  = {}
_test_x_path = os.path.join(DATA_DIR, "X_test.npy")

if os.path.exists(_test_x_path):
    logger.info("\nEvaluating on TRUE HOLDOUT TEST SET ...")
    X_test  = np.load(_test_x_path)
    y_test  = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    yc_test = np.load(os.path.join(DATA_DIR, "yc_test.npy"))
    logger.info(f"  Test sequences: {X_test.shape}  "
                f"y_reg: {y_test.shape}  y_cls: {yc_test.shape}")

    # Regression from primary model; classification averaged across ensemble
    _te_out     = model.predict(X_test, batch_size=256, verbose=0)
    y_pred_te   = _te_out[0]     # (N_test, N_HORIZONS)
    y_pred_c_te = _te_out[1]     # (N_test, N_HORIZONS, 3)

    if len(_ensemble) > 1:
        logger.info(f"  Ensemble-averaging test classification across {len(_ensemble)} models ...")
        _all_te     = np.array([m.predict(X_test, batch_size=256, verbose=0)[1]
                                for m in _ensemble])
        y_pred_c_te = _all_te.mean(axis=0)

    y_pred_cls_te = np.argmax(y_pred_c_te, axis=2)   # (N_test, N_HORIZONS)

    logger.info("")
    logger.info("  Test set metrics (true holdout):")
    for idx, h in enumerate(PREDICTION_HORIZONS):
        mae_    = float(np.mean(np.abs(y_pred_te[:, idx] - y_test[:, idx])))
        rmse_   = float(np.sqrt(np.mean((y_pred_te[:, idx] - y_test[:, idx]) ** 2)))
        mape_   = price_mape(y_test[:, idx], y_pred_te[:, idx])
        cls_acc = float(np.mean(y_pred_cls_te[:, idx] == yc_test[:, idx]))
        nn_mask = y_pred_cls_te[:, idx] != 0
        nn_cov  = float(nn_mask.mean())
        nn_acc  = float(np.mean(
            y_pred_cls_te[nn_mask, idx] == yc_test[nn_mask, idx]
        )) if nn_mask.sum() > 0 else 0.0

        test_overall[h] = dict(mae=mae_, rmse=rmse_, mape=mape_,
                                cls_acc=cls_acc, nn_acc=nn_acc, nn_cov=nn_cov)
        rep_str = classification_report(yc_test[:, idx], y_pred_cls_te[:, idx],
                                        target_names=CLASS_NAMES, zero_division=0)
        test_cls_reports[h] = rep_str

        logger.info(
            f"  {HORIZON_LABELS[h]:<12} ({h:2d}d):  MAE={mae_:.5f}  RMSE={rmse_:.5f}  "
            f"Price MAPE≈{mape_:.2f}%"
        )
        logger.info(
            f"    3-Class Acc={cls_acc:.2%}  "
            f"Non-Neutral Acc={nn_acc:.2%} [{nn_cov:.0%} coverage]"
        )
        logger.info(f"\n{rep_str}")

        cm_te = confusion_matrix(yc_test[:, idx], y_pred_cls_te[:, idx], labels=[0, 1, 2])
        plot_confusion_matrix(
            cm_te, CLASS_NAMES,
            title=f"BiLSTM Test Set — {HORIZON_LABELS[h]} ({h}d)",
            save_path=os.path.join(OUT_DIR, f"test_confusion_{h}d.png"),
        )
else:
    logger.warning(
        "Test set files not found — run preprocess_data.py to regenerate X_test.npy. "
        "True holdout evaluation will be skipped."
    )

# ── Text report ───────────────────────────────────────────────────────────────

report_lines = [
    "=" * 64,
    "  INTELLISTOCK — EVALUATION REPORT (v4)",
    f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
    "=" * 64,
    "",
    "DATASET",
    f"  Validation sequences : {len(X_val):,}",
    f"  Target horizons      : {PREDICTION_HORIZONS} trading days",
    f"  Classification       : 3-class (NEUTRAL=0, UP=1, DOWN=2)",
    "",
    "BILSTM+TRANSFORMER — VALIDATION METRICS PER HORIZON",
]
for h in PREDICTION_HORIZONS:
    m = overall[h]
    report_lines += [
        f"  {m['label']:<12} ({h:2d}d)",
        f"    MAE              = {m['mae']:.5f}  (log-return units)",
        f"    RMSE             = {m['rmse']:.5f}",
        f"    Price MAPE       = {m['mape']:.2f}%",
        f"    3-Class Acc      = {m['cls_acc']:.2%}",
        f"    Non-Neutral Acc  = {m['nn_acc']:.2%}  ({m['nn_cov']:.0%} coverage)",
        "",
    ]

report_lines += ["BILSTM — PER-CLASS PRECISION / RECALL / F1 (Validation)"]
for h in PREDICTION_HORIZONS:
    report_lines += [f"  {HORIZON_LABELS[h]} ({h}d):", bilstm_cls_reports[h], ""]

report_lines += [
    "PORTFOLIO METRICS (5-Day Horizon, UP-signal strategy)",
    f"  Transaction cost     = {COST_PER_TRADE*100:.1f}% per round-trip",
    f"  Sharpe Ratio (UP-signal, after costs) = {sharpe_model:.4f}",
    f"  Sharpe Ratio (buy-and-hold)           = {sharpe_bah:.4f}",
    "",
    "TEMPORAL CONSISTENCY (3 chronological folds, same model, 5-day)",
    "  Note: this is NOT walk-forward — the model is not retrained per fold.",
    "  It shows performance stability across time, not generalization.",
    f"  Fold size: {fold_size} sequences each",
]
for r in wf_results:
    report_lines.append(
        f"  Fold {r['fold']} [{r['start']}:{r['end']}]  "
        f"3-ClassAcc={r['cls_acc']:.2%}  MAE={r['mae']:.5f}  "
        f"Sharpe(model, after costs)={r['sharpe_m']:.3f}  "
        f"Sharpe(B&H)={r['sharpe_bh']:.3f}"
    )
report_lines += [
    f"  Mean 3-ClassAcc = {mean_acc:.2%}",
    f"  Mean Sharpe (model, after costs) = {mean_shr:.3f}",
    "",
    "BASELINE COMPARISONS",
]
for h in PREDICTION_HORIZONS:
    b = baselines[h]
    report_lines.append(
        f"  {HORIZON_LABELS[h]} ({h}d):  "
        f"Random={b['random']:.2%}  Momentum={b['momentum']:.2%}  "
        f"Model={b['model']:.2%}  (lift vs random: {(b['model']-b['random'])*100:+.1f}pp)"
    )

report_lines += ["", "LIGHTGBM BASELINE"] + lgbm_report

# ── True test set section ─────────────────────────────────────────────────────
if test_overall:
    report_lines += [
        "",
        "=" * 64,
        "  TRUE HOLDOUT TEST SET (post 2024-10-01 — never seen during training)",
        "=" * 64,
    ]
    for h in PREDICTION_HORIZONS:
        t = test_overall[h]
        report_lines += [
            f"  {HORIZON_LABELS[h]:<12} ({h:2d}d)",
            f"    MAE              = {t['mae']:.5f}",
            f"    RMSE             = {t['rmse']:.5f}",
            f"    Price MAPE       = {t['mape']:.2f}%",
            f"    3-Class Acc      = {t['cls_acc']:.2%}",
            f"    Non-Neutral Acc  = {t['nn_acc']:.2%}  ({t['nn_cov']:.0%} coverage)",
            "",
        ]
    report_lines += ["  PER-CLASS PRECISION / RECALL / F1 (Test Set)"]
    for h in PREDICTION_HORIZONS:
        report_lines += [f"  {HORIZON_LABELS[h]} ({h}d):", test_cls_reports[h], ""]
else:
    report_lines += [
        "",
        "TRUE HOLDOUT TEST SET: not evaluated (X_test.npy not found).",
        "Run preprocess_data.py to generate the test split.",
    ]

report_lines += [
    "",
    "OUTPUTS",
    "  error_distribution.png        — regression error histogram per horizon",
    "  mape_by_sector.png            — per-sector MAE by horizon",
    "  simulated_portfolio.png       — model vs buy-and-hold (with transaction costs)",
    "  actual_vs_predicted.png       — scatter: actual vs predicted log-returns",
    "  predicted_vs_actual_price.png — time-series: predicted vs actual (5-day)",
    "  monthly_mape.png              — monthly MAE drift (5-day)",
    "  confusion_5d.png              — BiLSTM val confusion matrix: 5-day",
    "  confusion_22d.png             — BiLSTM val confusion matrix: 22-day",
    "  lgbm_confusion_5d.png         — LightGBM confusion matrix: 5-day",
    "  lgbm_confusion_22d.png        — LightGBM confusion matrix: 22-day",
    "  filtered_accuracy.png         — accuracy vs confidence threshold (dual-axis)",
    "  uncertainty_distribution.png  — distribution of max class probability",
    "  calibration.png               — reliability diagram (UP/DOWN class calibration)",
    "  test_confusion_5d.png         — BiLSTM test set confusion matrix: 5-day",
    "  test_confusion_22d.png        — BiLSTM test set confusion matrix: 22-day",
    "=" * 64,
]

report_path = os.path.join(OUT_DIR, "report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

logger.info("")
for line in report_lines:
    logger.info(line)

logger.info(f"\nAll outputs saved to {OUT_DIR}/")
