"""
Train one BiLSTM model per sector (9 models total).

Why per-sector models?
  A universal model must compromise across IT, Banking, Energy, Pharma etc.
  Each sector has distinct return patterns, volatility regimes, and macro
  sensitivities.  Sector-specific models learn these without interference.

This script:
  1. Groups all 90 indicator CSVs by sector using SECTOR_MAP
  2. Loads each sector's stocks, applies the global scaler (already fitted),
     creates 120-day sequences with 3-horizon targets
  3. Trains the same BiLSTM architecture as train_model.py on that sector's data
  4. Saves each model to models/sectors/sector_{name}.keras

Run AFTER preprocess_data.py (needs feature_scaler.pkl).
Run: python scripts/train_sector_models.py
"""

import sys
import os
import logging

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Bidirectional, LSTM, Dense, Dropout,
    GlobalAveragePooling1D, LayerNormalization, Add,
    MultiHeadAttention, Reshape, Softmax,
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from utils.config import (
    FEATURE_COLS, SEQ_LENGTH, N_FEATURES, N_HORIZONS,
    PREDICTION_HORIZONS, SECTOR_MAP, ticker_to_sector,
)
from utils.losses import make_hybrid_loss
from utils.preprocessing import create_sequences, time_based_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

IND_DIR    = "data/indicators"
SCALER_PATH = "data/processed/feature_scaler.pkl"
OUT_DIR    = os.path.join("models", "sectors")
MIN_ROWS   = SEQ_LENGTH + 100

os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError("Global scaler not found. Run preprocess_data.py first.")

scaler = joblib.load(SCALER_PATH)
logger.info(f"Loaded global scaler from {SCALER_PATH}")

HORIZON_LABELS = {1: "Next Day  ", 5: "Next Week ", 22: "Next Month"}


# ── Model builder ─────────────────────────────────────────────────────────────

def build_model() -> Model:
    """BiLSTM + Transformer v4 — split heads, hybrid loss, label smoothing."""
    inputs = Input(shape=(SEQ_LENGTH, N_FEATURES), name="sequence_input")

    x = Bidirectional(LSTM(128, return_sequences=True), name="bilstm_1")(inputs)
    x = LayerNormalization(name="norm_bilstm")(x)
    x = Dropout(0.3, name="drop_bilstm")(x)

    x = Dense(64, name="proj_dmodel")(x)

    attn_out = MultiHeadAttention(
        num_heads=4, key_dim=16, dropout=0.1, name="mha"
    )(x, x)
    x = Add(name="add_1")([x, attn_out])
    x = LayerNormalization(name="norm_mha")(x)

    ff = Dense(128, activation="relu", name="ffn_1")(x)
    ff = Dense(64, name="ffn_2")(ff)
    ff = Dropout(0.1, name="drop_ffn")(ff)
    x  = Add(name="add_2")([x, ff])
    x  = LayerNormalization(name="norm_ffn")(x)

    x = GlobalAveragePooling1D(name="pool")(x)

    shared = Dense(128, activation="relu", name="fc_shared")(x)
    shared = Dropout(0.3, name="drop_shared")(shared)

    r = Dense(64, activation="relu", name="fc_reg")(shared)
    r = Dropout(0.2, name="drop_reg")(r)
    regression_out = Dense(N_HORIZONS, activation="linear", name="regression")(r)

    c = Dense(64, activation="relu", name="fc_cls")(shared)
    c = Dropout(0.2, name="drop_cls")(c)
    c_logits       = Dense(N_HORIZONS * 3, name="cls_logits")(c)
    c_reshaped     = Reshape((N_HORIZONS, 3), name="cls_reshape")(c_logits)
    classification_out = Softmax(axis=-1, name="classification")(c_reshaped)

    model = Model(inputs, [regression_out, classification_out])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4, clipnorm=1.0),
        loss={
            "regression":     make_hybrid_loss(alpha=0.7),
            "classification": tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        },
        loss_weights={"regression": 0.5, "classification": 1.0},
        metrics={"regression": "mae", "classification": "sparse_categorical_accuracy"},
    )
    return model


# ── Group indicator files by sector ──────────────────────────────────────────

all_files = [f for f in os.listdir(IND_DIR) if f.endswith(".csv")]

sector_files: dict[str, list[str]] = {}
for fname in all_files:
    sector = ticker_to_sector(fname)
    sector_files.setdefault(sector, []).append(fname)

logger.info("Sector file distribution:")
for s, files in sorted(sector_files.items()):
    logger.info(f"  {s:<15} {len(files)} stocks")

# ── Train one model per sector ────────────────────────────────────────────────

results = {}

for sector, files in sorted(sector_files.items()):
    if sector == "Other":
        logger.warning(f"Skipping {len(files)} unmapped stocks → {files}")
        continue

    logger.info("")
    logger.info("=" * 58)
    logger.info(f"  SECTOR: {sector}  ({len(files)} stocks)")
    logger.info("=" * 58)

    X_tr_all,  X_v_all  = [], []
    yr_tr_all, yr_v_all = [], []
    yc_tr_all, yc_v_all = [], []

    for fname in files:
        path = os.path.join(IND_DIR, fname)
        df   = pd.read_csv(path, parse_dates=["Date"], index_col="Date")

        if len(df) < MIN_ROWS:
            logger.warning(f"  SKIP {fname} — only {len(df)} rows")
            continue

        missing = [c for c in FEATURE_COLS if c not in df.columns]
        if missing:
            logger.warning(f"  SKIP {fname} — missing columns: {missing}")
            continue

        features = scaler.transform(df[FEATURE_COLS].values)
        close    = df["Close"].values

        X, y_reg, y_cls = create_sequences(features, close,
                                           seq_length=SEQ_LENGTH,
                                           horizons=PREDICTION_HORIZONS)
        if len(X) < 50:
            logger.warning(f"  SKIP {fname} — too few sequences: {len(X)}")
            continue

        split = int(len(X) * 0.8)
        X_tr_all.append(X[:split]);      X_v_all.append(X[split:])
        yr_tr_all.append(y_reg[:split]); yr_v_all.append(y_reg[split:])
        yc_tr_all.append(y_cls[:split]); yc_v_all.append(y_cls[split:])
        logger.info(f"  {fname}: train={split}, val={len(X)-split}")

    if not X_tr_all:
        logger.warning(f"  No usable data for {sector} — skipping.")
        continue

    X_train  = np.concatenate(X_tr_all)
    X_val    = np.concatenate(X_v_all)
    y_train  = np.concatenate(yr_tr_all)
    y_val    = np.concatenate(yr_v_all)
    yc_train = np.concatenate(yc_tr_all)
    yc_val   = np.concatenate(yc_v_all)
    logger.info(f"  Total: X_train={X_train.shape}  X_val={X_val.shape}")

    model = build_model()

    early_stop   = EarlyStopping(monitor="val_loss", patience=6,
                                  restore_best_weights=True, mode="min")
    lr_scheduler = ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                      patience=3, min_lr=1e-6, mode="min",
                                      verbose=0)

    model.fit(
        X_train,
        {"regression": y_train, "classification": yc_train},
        validation_data=(X_val, {"regression": y_val, "classification": yc_val}),
        epochs=40,
        batch_size=256,
        callbacks=[early_stop, lr_scheduler],
        verbose=1,
    )

    # Save sector model
    safe_name  = sector.lower().replace("/", "_").replace(" ", "_")
    model_path = os.path.join(OUT_DIR, f"sector_{safe_name}.keras")
    model.save(model_path)
    logger.info(f"  Saved → {model_path}")

    # Per-horizon evaluation
    outputs  = model.predict(X_val, verbose=0)
    y_pred_r = outputs[0]                          # (N, N_HORIZONS)
    y_pred_c = outputs[1]                          # (N, N_HORIZONS, 3)
    sector_metrics = {}
    for idx, h in enumerate(PREDICTION_HORIZONS):
        mae_     = float(np.mean(np.abs(y_pred_r[:, idx] - y_val[:, idx])))
        mape_    = float(np.mean(np.abs(
            np.exp(y_pred_r[:, idx]) - np.exp(y_val[:, idx])
        ) / np.exp(y_val[:, idx])) * 100)
        pred_cls = np.argmax(y_pred_c[:, idx, :], axis=1)
        dir_acc  = float(np.mean(pred_cls == yc_val[:, idx]))
        sector_metrics[h] = dict(mae=mae_, mape=mape_, dir_acc=dir_acc)
        logger.info(
            f"  {HORIZON_LABELS[h]} ({h:2d}d)  MAE={mae_:.5f}  "
            f"Price MAPE≈{mape_:.2f}%  3-ClassAcc={dir_acc:.2%}"
        )
    results[sector] = sector_metrics

# ── Summary table ─────────────────────────────────────────────────────────────

logger.info("")
logger.info("=" * 70)
logger.info("  SECTOR MODEL SUMMARY — Price MAPE by Horizon")
logger.info("=" * 70)
logger.info(f"  {'Sector':<18}  {'5-Day':>8}  {'22-Day':>8}")
logger.info("  " + "-" * 40)
for sector, metrics in sorted(results.items()):
    d5  = f"{metrics[5]['mape']:.2f}%"
    d22 = f"{metrics[22]['mape']:.2f}%"
    logger.info(f"  {sector:<18}  {d5:>8}  {d22:>8}")
logger.info("=" * 70)
logger.info(f"\nAll sector models saved to {OUT_DIR}/")
