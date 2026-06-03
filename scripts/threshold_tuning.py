"""
IntelliStock v5 — Threshold tuning for class-collapsed predictions.

Sweeps up_thresh and down_thresh over [0.08, 0.45] in 0.01 steps.
For each combo computes: UP precision/recall, DOWN precision/recall,
overall accuracy, and a simple Sharpe from raw returns.

Usage:
    python scripts/threshold_tuning.py
    python scripts/threshold_tuning.py --predictions data/features/v5_predictions.parquet
    python scripts/threshold_tuning.py --apply-best --backtest
"""
from __future__ import annotations

import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report

import os
os.makedirs("logs", exist_ok=True)
os.makedirs("models/evaluation", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/sanity_checks.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

EVAL_DIR  = Path("models/evaluation")
PRED_PATH = Path("data/features/v5_predictions.parquet")


def apply_threshold(
    prob_up: np.ndarray,
    prob_down: np.ndarray,
    up_thresh: float,
    down_thresh: float,
) -> np.ndarray:
    """
    Convert continuous probs to -1/0/1 labels using explicit thresholds.
    If prob_up >= up_thresh   → 1  (UP)
    If prob_down >= down_thresh → -1 (DOWN)
    Otherwise                 → 0  (NEUTRAL)
    In ties (both triggered), the higher prob wins.
    """
    n = len(prob_up)
    labels = np.zeros(n, dtype=np.int8)
    for i in range(n):
        u = prob_up[i]
        d = prob_down[i]
        if u >= up_thresh and d >= down_thresh:
            labels[i] = 1 if u >= d else -1
        elif u >= up_thresh:
            labels[i] = 1
        elif d >= down_thresh:
            labels[i] = -1
    return labels


def _simple_sharpe(pred: np.ndarray, actual: np.ndarray, ret_22d: np.ndarray) -> float:
    """
    Naive daily Sharpe: long on UP signal, short on DOWN, cash on NEUTRAL.
    Uses ret_22d as the realised return. rf = 7% annual.
    """
    position = pred.astype(float)   # +1 / 0 / -1
    returns  = position * ret_22d
    rf_daily = 0.07 / 252
    excess   = returns - rf_daily
    if excess.std() < 1e-9:
        return 0.0
    return float(excess.mean() / excess.std() * np.sqrt(252))


def sweep_thresholds(
    preds: pd.DataFrame,
    up_range: tuple  = (0.08, 0.45),
    down_range: tuple = (0.08, 0.45),
    step: float = 0.01,
) -> pd.DataFrame:
    """
    Full grid sweep. Returns DataFrame of results sorted by mean precision.
    """
    actual   = preds["actual_22d"].values.astype(int)
    prob_up  = preds["prob_up"].values.astype(float)
    prob_dn  = preds["prob_down"].values.astype(float)
    ret_22d  = preds["ret_22d"].values.astype(float) if "ret_22d" in preds.columns else np.zeros(len(preds))

    thresholds = np.arange(up_range[0], up_range[1] + step / 2, step)
    rows = []

    for ut in thresholds:
        for dt in thresholds:
            pred = apply_threshold(prob_up, prob_dn, ut, dt)

            n_up   = (pred ==  1).sum()
            n_dn   = (pred == -1).sum()
            n_neut = (pred ==  0).sum()
            pct_active = (n_up + n_dn) / len(pred) * 100

            # Precision / recall only where class is predicted
            up_prec = up_rec = dn_prec = dn_rec = 0.0
            if n_up > 0:
                up_prec = float(precision_score(actual, pred, labels=[1],  average="macro", zero_division=0))
                up_rec  = float(recall_score   (actual, pred, labels=[1],  average="macro", zero_division=0))
            if n_dn > 0:
                dn_prec = float(precision_score(actual, pred, labels=[-1], average="macro", zero_division=0))
                dn_rec  = float(recall_score   (actual, pred, labels=[-1], average="macro", zero_division=0))

            acc    = float((pred == actual).mean())
            sharpe = _simple_sharpe(pred, actual, ret_22d)
            mean_prec = (up_prec + dn_prec) / 2

            rows.append({
                "up_thresh":   round(ut, 3),
                "down_thresh": round(dt, 3),
                "n_UP":        int(n_up),
                "n_DOWN":      int(n_dn),
                "n_NEUTRAL":   int(n_neut),
                "pct_active":  round(pct_active, 2),
                "UP_precision":   round(up_prec, 4),
                "UP_recall":      round(up_rec,  4),
                "DOWN_precision": round(dn_prec, 4),
                "DOWN_recall":    round(dn_rec,  4),
                "accuracy":       round(acc,    4),
                "sharpe":         round(sharpe, 4),
                "mean_precision": round(mean_prec, 4),
            })

    df = pd.DataFrame(rows).sort_values("mean_precision", ascending=False).reset_index(drop=True)
    return df


def plot_precision_recall_curves(
    preds: pd.DataFrame,
    thresholds: np.ndarray,
    out_path: Path,
) -> None:
    """Plot UP and DOWN precision-recall curves as threshold varies."""
    actual  = preds["actual_22d"].values.astype(int)
    prob_up = preds["prob_up"].values.astype(float)
    prob_dn = preds["prob_down"].values.astype(float)

    up_precs, up_recs, dn_precs, dn_recs = [], [], [], []
    for t in thresholds:
        pred = apply_threshold(prob_up, prob_dn, t, t)   # symmetric sweep
        up_precs.append(precision_score(actual, pred, labels=[1],  average="macro", zero_division=0))
        up_recs.append( recall_score   (actual, pred, labels=[1],  average="macro", zero_division=0))
        dn_precs.append(precision_score(actual, pred, labels=[-1], average="macro", zero_division=0))
        dn_recs.append( recall_score   (actual, pred, labels=[-1], average="macro", zero_division=0))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Precision-Recall vs Threshold (symmetric up=down threshold)", fontsize=13)

    ax = axes[0]
    ax.plot(up_recs,  up_precs,  "b-o", markersize=3, label="UP")
    ax.plot(dn_recs,  dn_precs,  "r-s", markersize=3, label="DOWN")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(); ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.plot(thresholds, up_precs,  "b-", label="UP prec")
    ax2.plot(thresholds, up_recs,   "b--",label="UP rec")
    ax2.plot(thresholds, dn_precs,  "r-", label="DOWN prec")
    ax2.plot(thresholds, dn_recs,   "r--",label="DOWN rec")
    ax2.set_xlabel("Threshold"); ax2.set_ylabel("Score")
    ax2.set_title("Precision & Recall vs Threshold")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=120)
    plt.close()
    log.info(f"Precision-recall curves saved → {out_path}")


def run_backtest_with_threshold(
    preds: pd.DataFrame,
    up_thresh: float,
    down_thresh: float,
) -> dict:
    """Quick backtest using a specific threshold pair."""
    from scripts.backtest_v2 import run_backtest, bootstrap_sharpe_ci
    from pathlib import Path as _P

    preds = preds.copy()
    new_pred = apply_threshold(
        preds["prob_up"].values, preds["prob_down"].values,
        up_thresh, down_thresh,
    )
    preds["pred_22d"] = new_pred

    # Build price DataFrame
    price_rows = []
    ind_dir = _P("data/indicators")
    for ticker in preds["ticker"].unique():
        for suffix in (f"{ticker}_NS.csv", f"{ticker}.csv"):
            fpath = ind_dir / suffix
            if fpath.exists():
                df = pd.read_csv(str(fpath), index_col=0, parse_dates=True)[["Close"]]
                df.index = pd.to_datetime(df.index).normalize()
                df["ticker"] = ticker
                df["date"]   = df.index
                df = df.rename(columns={"Close": "close"})
                price_rows.append(df[["date", "ticker", "close"]])
                break

    if not price_rows:
        return {"error": "No price data found"}

    price_df = pd.concat(price_rows, ignore_index=True)
    vix      = pd.Series(15.0, index=preds["date"].unique())

    result  = run_backtest(preds, price_df, vix, horizon="22d",
                           rebalance_freq=22, initial_capital=1_000_000)
    return result["metrics"]


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Threshold sweep for v5 predictions")
    parser.add_argument("--predictions", default=str(PRED_PATH))
    parser.add_argument("--step",        default=0.01, type=float)
    parser.add_argument("--apply-best",  action="store_true",
                        help="Run backtest with best threshold after sweep")
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    if not pred_path.exists():
        print(f"[ERROR] Predictions not found: {pred_path}")
        print("Run: python scripts/train_v5.py --mode predict  first.")
        sys.exit(1)

    preds = pd.read_parquet(pred_path)
    preds["date"] = pd.to_datetime(preds["date"])

    print(f"\nLoaded {len(preds):,} predictions from {pred_path}")
    print(f"Columns: {list(preds.columns)}")

    # Show current distribution
    print("\n── Current prediction distribution (argmax, no threshold) ──")
    if "pred_22d" in preds.columns:
        vc = preds["pred_22d"].value_counts(normalize=True) * 100
        for cls, pct in sorted(vc.items()):
            label = {-1: "DOWN", 0: "NEUTRAL", 1: "UP"}.get(cls, str(cls))
            print(f"  {label:>8}: {pct:5.1f}%")

    print(f"\nSweeping thresholds (step={args.step}) …")
    sweep_df = sweep_thresholds(preds, step=args.step)

    out_csv = EVAL_DIR / "threshold_sweep.csv"
    sweep_df.to_csv(out_csv, index=False)
    print(f"\nFull sweep saved → {out_csv}  ({len(sweep_df):,} combinations)")

    # Top 5 by mean precision
    print("\n── Top 5 threshold combinations (by mean UP+DOWN precision) ──")
    print(f"{'up_thr':>7} {'dn_thr':>7} {'n_UP':>6} {'n_DN':>6} {'%active':>8} "
          f"{'UP_prec':>9} {'UP_rec':>8} {'DN_prec':>9} {'DN_rec':>8} "
          f"{'acc':>7} {'sharpe':>8}")
    print("-" * 95)
    for _, row in sweep_df.head(5).iterrows():
        print(f"{row.up_thresh:7.3f} {row.down_thresh:7.3f} "
              f"{row.n_UP:6d} {row.n_DOWN:6d} {row.pct_active:8.1f}% "
              f"{row.UP_precision:9.4f} {row.UP_recall:8.4f} "
              f"{row.DOWN_precision:9.4f} {row.DOWN_recall:8.4f} "
              f"{row.accuracy:7.4f} {row.sharpe:8.4f}")

    # Precision-recall curves
    thresholds = np.arange(0.08, 0.46, args.step)
    plot_precision_recall_curves(
        preds, thresholds,
        EVAL_DIR / "threshold_pr_curves.png",
    )

    best = sweep_df.iloc[0]
    print(f"\n★  Best threshold: up={best.up_thresh:.3f}, down={best.down_thresh:.3f}")
    print(f"   Mean precision: {best.mean_precision:.4f}  |  "
          f"Active trades: {best.pct_active:.1f}%  |  "
          f"Naive Sharpe: {best.sharpe:.4f}")

    if args.apply_best:
        print(f"\n── Backtest with best threshold (up={best.up_thresh}, down={best.down_thresh}) ──")
        try:
            metrics = run_backtest_with_threshold(preds, best.up_thresh, best.down_thresh)
            print(f"  CAGR:         {metrics.get('annual_return', 0)*100:.1f}%")
            print(f"  Sharpe:       {metrics.get('sharpe', 0):.3f}")
            print(f"  Max Drawdown: {metrics.get('max_drawdown', 0)*100:.1f}%")
            print(f"  Sortino:      {metrics.get('sortino', 0):.3f}")
        except Exception as e:
            print(f"  Backtest failed: {e}")
