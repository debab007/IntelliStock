"""
IntelliStock v5 — Meta-labeling (López de Prado, 2018, Ch. 3).
Primary model predicts direction; secondary model predicts P(primary is correct).
Only take a trade when meta_model.predict_proba >= 0.55.
"""
from __future__ import annotations

import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import logging
import os
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/sanity_checks.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

META_FEATURES = [
    "primary_confidence",
    "primary_margin",
    "india_vix",
    "india_vix_regime",
    "sent_finbert_mean",
    "sent_momentum",
    "fii_net_flow_z20",
    "vol_ratio",
    "days_to_result",
    "nifty_trend_20d",
] + [f"sector_{s}" for s in ["IT", "Banking", "FMCG", "Energy", "Auto",
                               "Metals", "Pharma", "Telecom", "Infra", "Other"]]

META_THRESHOLD = 0.55


# ── Feature builder ───────────────────────────────────────────────────────────

def build_meta_features(
    merged: pd.DataFrame,
    feature_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construct the meta-feature matrix from primary predictions + daily features.
    merged must have columns: ticker, date, pred_{horizon}, conf_{horizon}.
    feature_df is the 73-column daily feature dataframe indexed by (ticker, date).
    """
    from utils.config import SECTOR_MAP

    rows = []
    for _, row in merged.iterrows():
        ticker = row["ticker"]
        date   = row["date"]

        # Pull daily features for this (ticker, date)
        key = (ticker, date) if isinstance(feature_df.index, pd.MultiIndex) else date
        try:
            frow = feature_df.loc[key]
        except KeyError:
            frow = pd.Series(dtype=float)

        def _get(col: str, default: float = 0.0) -> float:
            return float(frow.get(col, default)) if len(frow) else default

        probs = np.array([
            row.get("prob_neutral", 0.33),
            row.get("prob_up",      0.33),
            row.get("prob_down",    0.33),
        ])
        sorted_probs = np.sort(probs)[::-1]
        confidence   = float(sorted_probs[0])
        margin       = float(sorted_probs[0] - sorted_probs[1])

        vix = _get("IndiaVIX_Level", 15.0)
        vix_regime = 0 if vix < 13 else (1 if vix < 25 else 2)

        sent_ema_5  = _get("sent_finbert_5d_ema")
        sent_mean   = _get("sent_finbert_mean")
        # Approximate 22d EMA as a 0.5× dampening
        sent_momentum = float(sent_ema_5 - sent_mean * 0.5)

        sector = SECTOR_MAP.get(ticker, "Other")
        sector_cols = {f"sector_{s}": 0.0 for s in
                       ["IT", "Banking", "FMCG", "Energy", "Auto",
                        "Metals", "Pharma", "Telecom", "Infra", "Other"]}
        sector_key = f"sector_{sector}"
        if sector_key in sector_cols:
            sector_cols[sector_key] = 1.0
        else:
            sector_cols["sector_Other"] = 1.0

        meta_row = {
            "primary_confidence": confidence,
            "primary_margin":     margin,
            "india_vix":          vix,
            "india_vix_regime":   float(vix_regime),
            "sent_finbert_mean":  sent_mean,
            "sent_momentum":      sent_momentum,
            "fii_net_flow_z20":   _get("fii_net_flow_z20"),
            "vol_ratio":          _get("Vol_Ratio", 1.0),
            "days_to_result":     _get("bse_days_to_result", 999.0),
            "nifty_trend_20d":    _get("Nifty_Return") * 20,
            **sector_cols,
        }
        rows.append(meta_row)

    return pd.DataFrame(rows, columns=META_FEATURES).fillna(0.0)


# ── Training ──────────────────────────────────────────────────────────────────

def train_meta_labeler(
    primary_preds: pd.DataFrame,
    actual_labels: pd.DataFrame,
    feature_df: pd.DataFrame,
    output_path: str = "models/v5/meta_labeler.pkl",
    horizon: str = "22d",
) -> lgb.LGBMClassifier:
    """
    Train the meta-labeling LightGBM classifier.

    primary_preds cols: [ticker, date, pred_5d, pred_22d, conf_5d, conf_22d]
    actual_labels cols: [ticker, date, label_5d, label_22d]
    feature_df:         73-column daily DataFrame (ticker, date) indexed
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    merged = primary_preds.merge(actual_labels, on=["ticker", "date"])
    pred_col  = f"pred_{horizon}"
    label_col = f"label_{horizon}"
    merged["meta_label"] = (merged[pred_col] == merged[label_col]).astype(int)

    X = build_meta_features(merged, feature_df)
    y = merged["meta_label"].values

    log.info(f"[MetaLabel] Dataset: {len(X)} samples, "
             f"positive rate={y.mean():.3f}")

    tscv = TimeSeriesSplit(n_splits=3)
    aucs: list[float] = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        clf = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05,
            num_leaves=31, random_state=42, verbose=-1,
        )
        clf.fit(X.iloc[train_idx], y[train_idx])
        preds = clf.predict_proba(X.iloc[val_idx])[:, 1]
        auc   = roc_auc_score(y[val_idx], preds)
        aucs.append(auc)
        log.info(f"[MetaLabel] Fold {fold+1} AUC: {auc:.3f}")

    print(f"[MetaLabel] AUC across folds: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")

    final_clf = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.05,
        num_leaves=31, random_state=42, verbose=-1,
    )
    final_clf.fit(X, y)
    joblib.dump(final_clf, output_path)
    log.info(f"[MetaLabel] Saved to {output_path}")
    return final_clf


def load_meta_labeler(path: str = "models/v5/meta_labeler.pkl"):
    """Load a saved meta-labeler."""
    return joblib.load(path)


def apply_meta_filter(
    meta_model,
    primary_preds: pd.DataFrame,
    feature_df: pd.DataFrame,
    threshold: float = META_THRESHOLD,
) -> np.ndarray:
    """
    Return boolean mask of shape (n_samples,).
    True = take the trade (meta model confident).
    """
    X = build_meta_features(primary_preds, feature_df)
    proba = meta_model.predict_proba(X)[:, 1]
    return proba >= threshold


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train meta-labeler")
    parser.add_argument("--horizon",  default="22d", choices=["5d", "22d"])
    parser.add_argument("--cutoff",   default="2024-10-01")
    parser.add_argument("--device",   default="auto")
    parser.add_argument("--output",   default="models/v5/meta_labeler.pkl")
    args = parser.parse_args()

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\n=== Sanity check: meta-labeling ===")
    np.random.seed(42)
    n = 200
    mock_preds = pd.DataFrame({
        "ticker":    ["TCS"] * n,
        "date":      pd.bdate_range("2023-01-01", periods=n),
        "pred_22d":  np.random.choice([-1, 0, 1], n),
        "pred_5d":   np.random.choice([-1, 0, 1], n),
        "conf_22d":  np.random.rand(n),
        "conf_5d":   np.random.rand(n),
        "prob_neutral": np.random.rand(n),
        "prob_up":   np.random.rand(n),
        "prob_down": np.random.rand(n),
    })
    mock_labels = pd.DataFrame({
        "ticker":   ["TCS"] * n,
        "date":     pd.bdate_range("2023-01-01", periods=n),
        "label_22d": np.random.choice([-1, 0, 1], n),
        "label_5d":  np.random.choice([-1, 0, 1], n),
    })
    mock_features = pd.DataFrame(
        np.random.randn(n, 10),
        index=pd.bdate_range("2023-01-01", periods=n),
        columns=["IndiaVIX_Level", "sent_finbert_mean", "sent_finbert_5d_ema",
                 "fii_net_flow_z20", "Vol_Ratio", "Nifty_Return",
                 "bse_days_to_result", "col8", "col9", "col10"],
    )
    try:
        X_test = build_meta_features(mock_preds, mock_features)
        PASS   = len(X_test) == n and set(META_FEATURES).issubset(X_test.columns)
    except Exception as e:
        PASS = False
        print(f"Error: {e}")

    status = "PASS" if PASS else "FAIL"
    print(f"Meta-feature matrix shape: {X_test.shape if PASS else 'N/A'}")
    print(f"Sanity check: {status}")
    log.info(f"meta_labeling.py sanity: {status}")

    # Train on real predictions if available
    pred_path = Path("data/features/v5_predictions.parquet")
    if not pred_path.exists():
        print("\n[MetaLabel] Run train_v5.py first to generate primary predictions,")
        print("            then re-run this script to train the meta-labeler.")
    else:
        print("\n=== Training meta-labeler on v5 predictions ===")
        preds = pd.read_parquet(pred_path)
        preds["date"] = pd.to_datetime(preds["date"])

        # Build actual labels from parquet files
        feat_dir = Path("data/features")
        label_rows = []
        for p in feat_dir.glob("*_v5_sequences.parquet"):
            ticker = p.stem.replace("_v5_sequences", "")
            try:
                df = pd.read_parquet(p, columns=["date", "y_5d", "y_22d"])
                df["date"] = pd.to_datetime(df["date"])
                df = df[df["date"] >= "2024-10-01"].reset_index(drop=True)
                df["ticker"]   = ticker
                df["label_5d"]  = (df["y_5d"].fillna(0) + 1).clip(0, 2).astype(int) - 1
                df["label_22d"] = (df["y_22d"].fillna(0) + 1).clip(0, 2).astype(int) - 1
                label_rows.append(df[["date", "ticker", "label_5d", "label_22d"]])
            except Exception:
                pass
        actual = pd.concat(label_rows, ignore_index=True)

        # Build a simple feature_df (use conf + prob columns from preds as proxy)
        feature_df = preds[["date", "ticker", "conf_22d", "prob_up", "prob_down",
                             "prob_neutral"]].copy()
        feature_df = feature_df.set_index(["ticker", "date"])

        # Rename preds columns to match train_meta_labeler expected names
        preds_in = preds.rename(columns={"actual_22d": "label_22d_check"})

        try:
            clf = train_meta_labeler(
                primary_preds=preds,
                actual_labels=actual,
                feature_df=feature_df,
                horizon=args.horizon,
            )
            print(f"[MetaLabel] Meta-labeler saved → models/v5/meta_labeler.pkl")
        except Exception as e:
            print(f"[MetaLabel] Training failed: {e}")
