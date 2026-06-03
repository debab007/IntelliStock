"""
Runs v4 ensemble inference on X_val and X_test, saves predicted log-returns.
Designed to run inside Docker where TensorFlow works.

Outputs:
  /tmp/y_pred_val.npy   — predicted log-returns for val set
  /tmp/y_pred_test.npy  — predicted log-returns for test set
"""
import os
import sys
import numpy as np

sys.path.append("/app")
import tensorflow as tf

DATA_DIR = "/app/data/processed"

print("Loading models ...")
ensemble = []
for i in range(10):
    p = f"/app/models/ensemble_{i}.keras"
    if os.path.exists(p):
        ensemble.append(tf.keras.models.load_model(p, compile=False))
if not ensemble:
    ensemble.append(tf.keras.models.load_model("/app/models/universal_transformer.keras", compile=False))
print(f"  {len(ensemble)} model(s) loaded")

for split in ["val", "test"]:
    X = np.load(os.path.join(DATA_DIR, f"X_{split}.npy"))
    print(f"Running inference on {split} set: {X.shape} ...")
    all_reg = []
    for m in ensemble:
        out = m.predict(X, batch_size=256, verbose=1)
        reg = out[0] if isinstance(out, (list, tuple)) else out
        all_reg.append(reg)
    y_pred = np.mean(all_reg, axis=0)
    out_path = f"/tmp/y_pred_{split}.npy"
    np.save(out_path, y_pred)
    print(f"  Saved {out_path}  shape={y_pred.shape}")

print("Done.")
