"""
Train the IntelliStock multi-horizon price regression model.

Architecture v4 — BiLSTM + Transformer with SPLIT heads:
  • 46 input features, 60-day lookback
  • BiLSTM(128) → Transformer encoder (MHA 4-head) → shared pool → Dense(128)
  • Regression branch: fc_reg Dense(64) → Dense(N_HORIZONS, linear)
  • Classification branch: fc_cls Dense(64) → Dense(N_HORIZONS*3) → Reshape → Softmax

Training improvements:
  • Class-weighted sample weights — reduces impact of NEUTRAL majority class
  • Ensemble of 5 models (different seeds) — gives real uncertainty estimates
  • All 5 saved as models/ensemble_{0..4}.keras
  • Seed-0 also saved as models/universal_transformer.keras (backward compat)

Run: python scripts/train_model.py
"""

import sys
import os
import logging

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Bidirectional, LSTM, Dense, Dropout,
    GlobalAveragePooling1D, LayerNormalization, Add,
    MultiHeadAttention, Reshape, Softmax,
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from utils.config import (
    SEQ_LENGTH, N_FEATURES, N_HORIZONS, PREDICTION_HORIZONS, N_ENSEMBLE_MODELS
)
from utils.losses import make_hybrid_loss, WeightedSparseCCE
from utils.visualization import plot_training_curves

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DATA_DIR   = "data/processed"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
X_train  = np.load(os.path.join(DATA_DIR, "X_train.npy")).astype(np.float32)
X_val    = np.load(os.path.join(DATA_DIR, "X_val.npy")).astype(np.float32)
y_train  = np.load(os.path.join(DATA_DIR, "y_train.npy")).astype(np.float32)
y_val    = np.load(os.path.join(DATA_DIR, "y_val.npy")).astype(np.float32)
yc_train = np.load(os.path.join(DATA_DIR, "yc_train.npy")).astype(np.int32)
yc_val   = np.load(os.path.join(DATA_DIR, "yc_val.npy")).astype(np.int32)

logger.info(f"Train: {X_train.shape}  |  Val: {X_val.shape}")
logger.info(f"y_reg train: {y_train.shape}  |  y_cls train: {yc_train.shape}")
logger.info(f"Features: {N_FEATURES}  |  SEQ_LENGTH: {SEQ_LENGTH}  |  Horizons: {PREDICTION_HORIZONS}")

# ── Class weights (NEUTRAL/UP/DOWN) from 5-day horizon distribution ──────────
cw_vals = compute_class_weight("balanced",
                               classes=np.array([0, 1, 2]),
                               y=yc_train[:, 0])
logger.info(f"Class weights (NEUTRAL/UP/DOWN): {cw_vals.round(3)}")

# ── Dataset factory (clean 2-tuple — weighting is inside the loss) ───────────
BATCH_SIZE = 64

def make_dataset(X, y_reg, y_cls, batch_size, shuffle=False):
    n = len(X)
    def gen():
        indices = np.arange(n)
        if shuffle:
            np.random.shuffle(indices)
        for i in range(0, n, batch_size):
            b = indices[i : i + batch_size]
            yield (
                X[b],
                {"regression": y_reg[b], "classification": y_cls[b]},
            )
    return tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec(shape=(None, X.shape[1], X.shape[2]), dtype=tf.float32),
            {
                "regression":     tf.TensorSpec(shape=(None, y_reg.shape[1]), dtype=tf.float32),
                "classification": tf.TensorSpec(shape=(None, y_cls.shape[1]), dtype=tf.int32),
            },
        ),
    ).prefetch(tf.data.AUTOTUNE)

train_ds = make_dataset(X_train, y_train, yc_train, BATCH_SIZE,     shuffle=True)
val_ds   = make_dataset(X_val,   y_val,   yc_val,   BATCH_SIZE * 2)


# ── Model builder ─────────────────────────────────────────────────────────────
def build_model() -> Model:
    """BiLSTM + Transformer v4 — split heads, hybrid loss."""
    inputs = Input(shape=(SEQ_LENGTH, N_FEATURES), name="sequence_input")

    x = Bidirectional(LSTM(128, return_sequences=True), name="bilstm_1")(inputs)
    x = LayerNormalization(name="norm_bilstm")(x)
    x = Dropout(0.3, name="drop_bilstm")(x)

    x = Dense(64, name="proj_dmodel")(x)

    attn_out = MultiHeadAttention(num_heads=4, key_dim=16, dropout=0.1, name="mha")(x, x)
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
    c_logits           = Dense(N_HORIZONS * 3, name="cls_logits")(c)
    c_reshaped         = Reshape((N_HORIZONS, 3), name="cls_reshape")(c_logits)
    classification_out = Softmax(axis=-1, name="classification")(c_reshaped)

    model = Model(inputs, [regression_out, classification_out],
                  name="IntelliStock_MultiTask_v4")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4, clipnorm=1.0),
        loss={
            "regression":     make_hybrid_loss(alpha=0.7),
            "classification": WeightedSparseCCE(cw_vals),
        },
        loss_weights={"regression": 0.5, "classification": 1.0},
        metrics={
            "regression":     "mae",
            "classification": "sparse_categorical_accuracy",
        },
    )
    return model


# ── Train ensemble ────────────────────────────────────────────────────────────
ENSEMBLE_SEEDS = [42, 7, 13, 21, 99]
HORIZON_LABELS = {5: "Next Week ", 22: "Next Month"}
CLASS_NAMES    = ["NEUTRAL", "UP", "DOWN"]

ensemble_models = []

for seed_i, seed in enumerate(ENSEMBLE_SEEDS[:N_ENSEMBLE_MODELS]):
    logger.info("")
    logger.info(f"{'='*60}")
    logger.info(f"  Training ensemble model {seed_i + 1}/{N_ENSEMBLE_MODELS}  (seed={seed})")
    logger.info(f"{'='*60}")

    tf.random.set_seed(seed)
    np.random.seed(seed)

    model = build_model()
    if seed_i == 0:
        model.summary()

    early_stop   = EarlyStopping(monitor="val_loss", patience=10,
                                  restore_best_weights=True, mode="min")
    lr_scheduler = ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                      patience=4, min_lr=1e-6, mode="min", verbose=1)

    STEPS_PER_EPOCH = len(X_train) // BATCH_SIZE
    VAL_STEPS       = len(X_val)   // (BATCH_SIZE * 2)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=50,
        steps_per_epoch=STEPS_PER_EPOCH,
        validation_steps=VAL_STEPS,
        callbacks=[early_stop, lr_scheduler],
        verbose=1,
    )

    save_path = os.path.join(MODELS_DIR, f"ensemble_{seed_i}.keras")
    model.save(save_path)
    logger.info(f"  Saved → {save_path}")
    ensemble_models.append(model)

    # Save seed-0 as universal_transformer for backward compat
    if seed_i == 0:
        model.save(os.path.join(MODELS_DIR, "universal_transformer.keras"))
        logger.info("  Copied → models/universal_transformer.keras")

    plot_training_curves(
        history,
        save_path=os.path.join(MODELS_DIR, f"training_loss_seed{seed_i}.png"),
    )

    # Per-horizon quick eval for this model
    outputs  = model.predict(X_val, verbose=0)
    y_pred_r = outputs[0]
    y_pred_c = outputs[1]
    logger.info("")
    for idx, h in enumerate(PREDICTION_HORIZONS):
        mae_     = float(np.mean(np.abs(y_pred_r[:, idx] - y_val[:, idx])))
        pred_cls = np.argmax(y_pred_c[:, idx, :], axis=1)
        dir_acc  = float(np.mean(pred_cls == yc_val[:, idx]))
        logger.info(
            f"  {HORIZON_LABELS[h]} ({h:2d}d): MAE={mae_:.5f}  3-ClassAcc={dir_acc:.2%}"
        )

# ── Save averaged ensemble val probabilities ──────────────────────────────────
logger.info("\nComputing ensemble-averaged val probabilities ...")
all_probs = np.mean(
    [m.predict(X_val, verbose=0)[1] for m in ensemble_models], axis=0
)   # (N_val, N_HORIZONS, 3)
np.save(os.path.join(DATA_DIR, "ensemble_val_probs.npy"), all_probs)
logger.info(f"Saved → data/processed/ensemble_val_probs.npy  shape={all_probs.shape}")

# ── Final ensemble evaluation ──────────────────────────────────────────────────
logger.info("")
logger.info("=" * 64)
logger.info("  ENSEMBLE EVALUATION (averaged probabilities, Val Set)")
logger.info("=" * 64)
for idx, h in enumerate(PREDICTION_HORIZONS):
    pred_cls = np.argmax(all_probs[:, idx, :], axis=1)
    dir_acc  = float(np.mean(pred_cls == yc_val[:, idx]))
    dist     = dict(zip(*np.unique(pred_cls, return_counts=True)))
    logger.info(
        f"  {HORIZON_LABELS[h]} ({h:2d}d): 3-ClassAcc={dir_acc:.2%}  "
        f"Pred dist={dist}"
    )
logger.info("=" * 64)
logger.info(f"\nAll {N_ENSEMBLE_MODELS} ensemble models saved to {MODELS_DIR}/")
