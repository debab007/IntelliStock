"""
Step 3 — Scale features and build training sequences.

Loads indicator CSVs from data/indicators/, fits a single global MinMaxScaler,
then creates 60-day sliding window sequences with:
  - Percentile-based classification thresholds (per-stock, per-horizon)
  - Proper 3-way temporal split: train / val / test (no data leakage)
    - test:  sequences whose end date >= TEST_CUTOFF_DATE (true holdout)
    - val:   last 20% of pre-test sequences per stock
    - train: first 80% of pre-test sequences per stock
  - class_return_stats.json: mean UP/DOWN log-return per horizon (for predict.py)

Run: python scripts/preprocess_data.py
"""

import sys
import os
import json
import logging

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import numpy as np
import pandas as pd
import joblib

from utils.preprocessing import fit_global_scaler, create_sequences
from utils.config import FEATURE_COLS, SEQ_LENGTH, PREDICTION_HORIZONS, TEST_CUTOFF_DATE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

IND_DIR = "data/indicators"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

MIN_ROWS = SEQ_LENGTH + max(PREDICTION_HORIZONS) + 50

# 1) Load all indicator dataframes
files_all = [f for f in os.listdir(IND_DIR) if f.endswith(".csv")]
files, stock_dfs = [], []
for file in sorted(files_all):
    path = os.path.join(IND_DIR, file)
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        logger.warning(f"SKIP {file} — missing columns: {missing[:3]}...")
        continue
    if len(df) < MIN_ROWS:
        logger.warning(f"SKIP {file} — only {len(df)} rows (need >= {MIN_ROWS})")
        continue
    files.append(file)
    stock_dfs.append(df)

logger.info(f"Loaded {len(stock_dfs)} usable stocks from {IND_DIR}/ "
            f"(skipped {len(files_all) - len(stock_dfs)})")

# 2) Fit scaler on TRAINING-PERIOD rows only (pre-cutoff)
# Fitting on val/test rows would leak future min/max values into the scaler,
# causing historical sequences to be normalised relative to data they predate.
cutoff = pd.Timestamp(TEST_CUTOFF_DATE)
train_only_dfs = [df[df.index < cutoff] for df in stock_dfs]
train_only_dfs = [d for d in train_only_dfs if len(d) >= 50]
if not train_only_dfs:
    raise ValueError("No training-period data found. Check TEST_CUTOFF_DATE and data range.")
scaler = fit_global_scaler(train_only_dfs, FEATURE_COLS)
joblib.dump(scaler, os.path.join(OUT_DIR, "feature_scaler.pkl"))
logger.info(f"Saved scaler (fitted on {len(train_only_dfs)} pre-cutoff stock windows) "
            f"→ data/processed/feature_scaler.pkl")

# 3) Build sequences per stock with 3-way temporal split
max_h  = max(PREDICTION_HORIZONS)

X_tr_all,  X_v_all,  X_te_all  = [], [], []
yr_tr_all, yr_v_all, yr_te_all = [], [], []
yc_tr_all, yc_v_all, yc_te_all = [], [], []

# Accumulators for class_return_stats (training data only)
ret_accum = {h: {"up": [], "dn": []} for h in PREDICTION_HORIZONS}

for df, file in zip(stock_dfs, files):
    features_scaled = scaler.transform(df[FEATURE_COLS].values)
    close           = df["Close"].values
    dates           = df.index

    # --- Percentile-based thresholds (per-stock, per-horizon) ----------------
    # Compute all forward log-returns for this stock
    fwd_rets = {}
    for h in PREDICTION_HORIZONS:
        rets = []
        for i in range(SEQ_LENGTH, len(close) - h + 1):
            rets.append(float(np.log(close[i + h - 1] / close[i - 1])))
        fwd_rets[h] = np.array(rets)

    thresholds = []
    for h in PREDICTION_HORIZONS:
        pct_thresh = np.percentile(np.abs(fwd_rets[h]), 33) if len(fwd_rets[h]) > 0 else 0.01
        min_thresh = 0.005 if h <= 5 else 0.01
        thresholds.append(max(pct_thresh, min_thresh))

    # --- Build sequences -----------------------------------------------------
    X, y_reg, y_cls = create_sequences(
        features_scaled, close,
        seq_length=SEQ_LENGTH,
        horizons=PREDICTION_HORIZONS,
        cls_thresholds=thresholds,
    )
    if len(X) == 0:
        continue

    # Date of the last input day for each sequence (sequence ends at index i-1)
    seq_end_dates = dates[SEQ_LENGTH - 1: SEQ_LENGTH - 1 + len(X)]

    # --- 3-way split by date -------------------------------------------------
    test_mask = seq_end_dates >= cutoff
    pre_test  = ~test_mask

    X_pre     = X[pre_test];    y_reg_pre = y_reg[pre_test]; y_cls_pre = y_cls[pre_test]
    X_test_s  = X[test_mask];   y_reg_te  = y_reg[test_mask]; y_cls_te = y_cls[test_mask]

    if len(X_pre) < 10:
        if len(X_test_s) > 0:
            X_te_all.append(X_test_s)
            yr_te_all.append(y_reg_te)
            yc_te_all.append(y_cls_te)
        continue

    split       = int(len(X_pre) * 0.8)
    X_tr_s      = X_pre[:split];   X_v_s  = X_pre[split:]
    y_reg_tr_s  = y_reg_pre[:split]; y_reg_v_s = y_reg_pre[split:]
    y_cls_tr_s  = y_cls_pre[:split]; y_cls_v_s = y_cls_pre[split:]

    X_tr_all.append(X_tr_s);   X_v_all.append(X_v_s)
    yr_tr_all.append(y_reg_tr_s); yr_v_all.append(y_reg_v_s)
    yc_tr_all.append(y_cls_tr_s); yc_v_all.append(y_cls_v_s)
    if len(X_test_s) > 0:
        X_te_all.append(X_test_s)
        yr_te_all.append(y_reg_te)
        yc_te_all.append(y_cls_te)

    # Collect UP/DOWN conditional returns from training data
    for j, h in enumerate(PREDICTION_HORIZONS):
        up_mask = y_cls_tr_s[:, j] == 1
        dn_mask = y_cls_tr_s[:, j] == 2
        if up_mask.sum() > 0:
            ret_accum[h]["up"].extend(y_reg_tr_s[up_mask, j].tolist())
        if dn_mask.sum() > 0:
            ret_accum[h]["dn"].extend(y_reg_tr_s[dn_mask, j].tolist())

    logger.info(f"  {file}: pre-test={len(X_pre)}  "
                f"(train={split}, val={len(X_pre)-split})  "
                f"test={len(X_test_s)}")

# 4) Concatenate and save
X_train   = np.concatenate(X_tr_all,  axis=0)
X_val     = np.concatenate(X_v_all,   axis=0)
y_train   = np.concatenate(yr_tr_all, axis=0)
y_val     = np.concatenate(yr_v_all,  axis=0)
yc_train  = np.concatenate(yc_tr_all, axis=0)
yc_val    = np.concatenate(yc_v_all,  axis=0)

np.save(os.path.join(OUT_DIR, "X_train.npy"),  X_train)
np.save(os.path.join(OUT_DIR, "X_val.npy"),    X_val)
np.save(os.path.join(OUT_DIR, "y_train.npy"),  y_train)
np.save(os.path.join(OUT_DIR, "y_val.npy"),    y_val)
np.save(os.path.join(OUT_DIR, "yc_train.npy"), yc_train)
np.save(os.path.join(OUT_DIR, "yc_val.npy"),   yc_val)

if X_te_all:
    X_test  = np.concatenate(X_te_all,  axis=0)
    y_test  = np.concatenate(yr_te_all, axis=0)
    yc_test = np.concatenate(yc_te_all, axis=0)
    np.save(os.path.join(OUT_DIR, "X_test.npy"),  X_test)
    np.save(os.path.join(OUT_DIR, "y_test.npy"),  y_test)
    np.save(os.path.join(OUT_DIR, "yc_test.npy"), yc_test)
    logger.info(f"Test:  X={X_test.shape}  y_reg={y_test.shape}  y_cls={yc_test.shape}")
else:
    logger.warning("No test sequences found after TEST_CUTOFF_DATE — check your data range.")

logger.info(f"Train: X={X_train.shape}  y_reg={y_train.shape}  y_cls={yc_train.shape}")
logger.info(f"Val:   X={X_val.shape}    y_reg={y_val.shape}    y_cls={yc_val.shape}")

# Class distribution summary
for j, h in enumerate(PREDICTION_HORIZONS):
    dist = dict(zip(*np.unique(yc_train[:, j], return_counts=True)))
    logger.info(f"  {h}d class dist (train): {dist}")

# 5) Save class conditional return statistics (for predict.py)
ret_stats = {}
for h in PREDICTION_HORIZONS:
    up_rets = np.array(ret_accum[h]["up"])
    dn_rets = np.array(ret_accum[h]["dn"])
    ret_stats[str(h)] = {
        "up_mean": float(np.mean(up_rets)) if len(up_rets) > 0 else 0.025,
        "dn_mean": float(np.mean(dn_rets)) if len(dn_rets) > 0 else -0.025,
        "up_std":  float(np.std(up_rets))  if len(up_rets) > 0 else 0.03,
        "dn_std":  float(np.std(dn_rets))  if len(dn_rets) > 0 else 0.03,
    }
    logger.info(
        f"  {h}d return stats: UP mean={ret_stats[str(h)]['up_mean']:.4f}, "
        f"DN mean={ret_stats[str(h)]['dn_mean']:.4f}"
    )

stats_path = os.path.join(OUT_DIR, "class_return_stats.json")
with open(stats_path, "w") as f:
    json.dump(ret_stats, f, indent=2)
logger.info(f"Saved class return stats → {stats_path}")
logger.info("Done — all arrays saved to data/processed/")
