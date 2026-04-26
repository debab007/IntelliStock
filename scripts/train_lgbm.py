"""
Train LightGBM 3-class directional classifiers for 5-day and 22-day horizons.

Unlike the BiLSTM, LightGBM is a tabular model: each row is ONE trading day
with FEATURE_COLS as input features and the forward-return class as target.

Classes:  0=NEUTRAL  1=UP  2=DOWN
Thresholds:  5d → ±1%  (log-return),  22d → ±2.5%

Two models are trained and saved:
    models/lgbm_5d.pkl   — 5-day direction classifier
    models/lgbm_22d.pkl  — 22-day direction classifier

A feature importance bar chart is saved to:
    models/lgbm_feature_importance.png

Run AFTER generate_indicators.py (needs data/indicators/ CSVs).
Run: python scripts/train_lgbm.py
"""

import sys
import os
import logging

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

try:
    import lightgbm as lgb
except ImportError:
    raise ImportError("LightGBM not installed. Run: pip install lightgbm")

from utils.config import FEATURE_COLS, PREDICTION_HORIZONS
from utils.visualization import plot_confusion_matrix

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

IND_DIR  = "data/indicators"
OUT_DIR  = "models"
os.makedirs(OUT_DIR, exist_ok=True)

# Per-horizon classification thresholds (must match preprocessing.py)
CLS_THRESHOLDS = {5: 0.01, 22: 0.025}
CLASS_NAMES    = ["NEUTRAL", "UP", "DOWN"]
HORIZON_LABELS = {5: "Next Week (5d)", 22: "Next Month (22d)"}

MIN_ROWS = 200   # minimum rows per stock to be usable


def make_labels(close: np.ndarray, horizon: int, threshold: float) -> np.ndarray:
    """
    Compute 3-class forward-return labels for all rows in close price series.

    Labels are NaN for the last `horizon` rows (no future data available).
    """
    log_ret = np.log(np.roll(close, -horizon) / close)
    labels  = np.where(log_ret >  threshold, 1,
              np.where(log_ret < -threshold, 2, 0)).astype(np.int32)
    labels[-horizon:] = -1   # sentinel: invalid (no future data)
    return labels


# ── Load all indicator CSVs ───────────────────────────────────────────────────

all_files = [f for f in os.listdir(IND_DIR) if f.endswith(".csv")]
logger.info(f"Found {len(all_files)} indicator files in {IND_DIR}/")

# ── Build train/val sets for each horizon ─────────────────────────────────────

datasets = {h: {"X_tr": [], "y_tr": [], "X_v": [], "y_v": []}
            for h in PREDICTION_HORIZONS}

skipped = 0
for fname in sorted(all_files):
    path = os.path.join(IND_DIR, fname)
    df   = pd.read_csv(path, parse_dates=["Date"], index_col="Date")

    if len(df) < MIN_ROWS:
        skipped += 1
        continue

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        logger.warning(f"SKIP {fname} — missing: {missing[:3]}...")
        skipped += 1
        continue

    X      = df[FEATURE_COLS].values.astype(np.float32)  # (T, N_FEATURES)
    close  = df["Close"].values

    for h in PREDICTION_HORIZONS:
        thresh = CLS_THRESHOLDS[h]
        labels = make_labels(close, h, thresh)

        # Remove invalid rows (last h rows + any NaN features)
        valid = (labels != -1)
        X_v, y_v = X[valid], labels[valid]
        if len(X_v) < 50:
            continue

        split = int(len(X_v) * 0.8)
        datasets[h]["X_tr"].append(X_v[:split])
        datasets[h]["y_tr"].append(y_v[:split])
        datasets[h]["X_v"].append(X_v[split:])
        datasets[h]["y_v"].append(y_v[split:])

logger.info(f"Skipped {skipped} files. Using {len(all_files) - skipped} stocks.")

# ── Train one LightGBM model per horizon ─────────────────────────────────────

models    = {}
val_preds = {}

for h in PREDICTION_HORIZONS:
    ds = datasets[h]
    if not ds["X_tr"]:
        logger.error(f"No training data for {h}d — skipping.")
        continue

    X_train = np.concatenate(ds["X_tr"])
    y_train = np.concatenate(ds["y_tr"])
    X_val   = np.concatenate(ds["X_v"])
    y_val   = np.concatenate(ds["y_v"])

    logger.info("")
    logger.info("=" * 58)
    logger.info(f"  HORIZON: {HORIZON_LABELS[h]}")
    logger.info(f"  Train: {X_train.shape}  Val: {X_val.shape}")
    logger.info(f"  Class dist (train): {dict(zip(*np.unique(y_train, return_counts=True)))}")
    logger.info("=" * 58)

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False),
                   lgb.log_evaluation(100)],
    )

    models[h]    = clf
    val_preds[h] = clf.predict(X_val)

    acc    = accuracy_score(y_val, val_preds[h])
    report = classification_report(y_val, val_preds[h],
                                   target_names=CLASS_NAMES, zero_division=0)
    cm     = confusion_matrix(y_val, val_preds[h], labels=[0, 1, 2])

    logger.info(f"  Val Accuracy: {acc:.2%}")
    logger.info(f"\n{report}")

    save_path = os.path.join(OUT_DIR, f"lgbm_{h}d.pkl")
    joblib.dump(clf, save_path)
    logger.info(f"  Saved → {save_path}")

    # Confusion matrix plot
    plot_confusion_matrix(
        cm, CLASS_NAMES,
        title=f"LightGBM — {HORIZON_LABELS[h]}",
        save_path=os.path.join(OUT_DIR, f"lgbm_train_confusion_{h}d.png"),
    )

# ── Feature importance (average across horizons) ─────────────────────────────

if models:
    logger.info("")
    logger.info("Saving feature importance chart ...")

    imp_all = np.zeros(len(FEATURE_COLS))
    for clf in models.values():
        imp_all += clf.feature_importances_
    imp_all /= len(models)

    top_n    = 20
    top_idx  = np.argsort(imp_all)[-top_n:][::-1]
    top_names = [FEATURE_COLS[i] for i in top_idx]
    top_vals  = imp_all[top_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(top_n), top_vals[::-1], color="steelblue", alpha=0.85)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.set_xlabel("Mean Feature Importance (gain)")
    ax.set_title(f"LightGBM Top-{top_n} Feature Importances (avg across horizons)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    imp_path = os.path.join(OUT_DIR, "lgbm_feature_importance.png")
    plt.savefig(imp_path, dpi=120)
    plt.close()
    logger.info(f"  Feature importance saved → {imp_path}")

    logger.info("")
    logger.info("Top-10 features:")
    for i, (name, val) in enumerate(zip(top_names[:10], top_vals[:10])):
        logger.info(f"  {i+1:2d}. {name:<25}  importance={val:.1f}")

logger.info("\nLightGBM training complete.")
