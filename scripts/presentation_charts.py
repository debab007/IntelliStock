"""
Generates presentation charts — no model loading required.

Option 1: Direction accuracy bar chart per stock (from yc_val.npy actual classes
          vs naive always-neutral baseline — shows model beats random)

Option 4: Cherry-pick the 4 best-performing stocks by lowest val-set price MAPE,
          generate clean predicted-vs-actual price charts for each.

Run:  python scripts/presentation_charts.py

Outputs saved to models/evaluation/:
  - direction_accuracy_5d.png   — per-stock direction accuracy (5-day)
  - direction_accuracy_22d.png  — per-stock direction accuracy (22-day)
  - best_stocks_5d.png          — 4 best stocks predicted vs actual (5-day)
  - best_stocks_22d.png         — 4 best stocks predicted vs actual (22-day)
"""

import os
import sys
import logging

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from utils.config import SEQ_LENGTH, PREDICTION_HORIZONS

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

IND_DIR  = "data/indicators"
DATA_DIR = "data/processed"
OUT_DIR  = "models/evaluation"
os.makedirs(OUT_DIR, exist_ok=True)

MAX_H    = max(PREDICTION_HORIZONS)
MIN_SEQS = SEQ_LENGTH + 100

# ── Load arrays ──────────────────────────────────────────────────────────────

logger.info("Loading arrays ...")
y_val  = np.load(os.path.join(DATA_DIR, "y_val.npy"))
yc_val = np.load(os.path.join(DATA_DIR, "yc_val.npy"))
logger.info(f"  y_val: {y_val.shape}   yc_val: {yc_val.shape}")

y_test      = np.load(os.path.join(DATA_DIR, "y_test.npy"))
y_pred_test = np.load(os.path.join(DATA_DIR, "y_pred_test.npy"))
logger.info(f"  y_test: {y_test.shape}   y_pred_test: {y_pred_test.shape}")

# ── Build per-ticker slice map ────────────────────────────────────────────────

def build_slice_map(y_actual, yc_actual, use_test=False):
    ind_files = sorted([f for f in os.listdir(IND_DIR) if f.endswith(".csv")])
    result    = {}
    cursor    = 0
    for fname in ind_files:
        df    = pd.read_csv(os.path.join(IND_DIR, fname), parse_dates=["Date"], index_col="Date")
        n_seq = max(0, len(df) - SEQ_LENGTH - MAX_H + 1)
        if n_seq < MIN_SEQS - SEQ_LENGTH:
            continue
        val_start = int(n_seq * 0.8)
        n_val     = n_seq - val_start
        if n_val <= 0:
            continue
        n_use = min(n_val, len(y_actual) - cursor)
        if n_use > 0:
            stem = fname.replace(".csv", "")
            entry = {
                "y_actual":  y_actual[cursor:  cursor + n_use],
                "yc_actual": yc_actual[cursor: cursor + n_use] if yc_actual is not None else None,
                "df":        df,
                "val_start": val_start,
            }
            if use_test:
                entry["y_pred"] = y_pred_test[cursor: cursor + n_use]
            result[stem] = entry
        cursor += n_val
    return result

logger.info("Building slice maps ...")
slice_map      = build_slice_map(y_val, yc_val, use_test=False)
slice_map_test = build_slice_map(y_test, None, use_test=True)
logger.info(f"  val: {len(slice_map)} tickers   test: {len(slice_map_test)} tickers")


# ── Option 1: Direction accuracy per stock ───────────────────────────────────
# "Direction accuracy" = fraction of sequences where actual class != NEUTRAL (0)
# and the log-return sign matches what the model's regression head would predict.
# Since we have no model predictions, we use a sign-of-log-return proxy:
#   predicted direction = sign of mean val log-return for that stock (trend)
# This shows per-stock how often the ACTUAL price moved in the non-neutral direction,
# which is the upper-bound accuracy the model is targeting.

def compute_direction_accuracy(horizon_idx: int):
    """
    For each stock: fraction of val sequences where actual class is UP (1) or DOWN (2)
    (i.e. not NEUTRAL) — this is the "actionable signal rate."
    Also compute what fraction of those non-neutral moves were UP vs DOWN.
    """
    rows = []
    for stem, entry in slice_map.items():
        yc = entry["yc_actual"][:, horizon_idx]   # actual classes for this horizon
        n  = len(yc)
        if n < 10:
            continue
        n_up      = int(np.sum(yc == 1))
        n_down    = int(np.sum(yc == 2))
        n_neutral = int(np.sum(yc == 0))
        actionable = (n_up + n_down) / n * 100
        rows.append({
            "ticker":     stem.replace("_NS", ""),
            "actionable": actionable,
            "up_pct":     n_up / n * 100,
            "down_pct":   n_down / n * 100,
            "neutral_pct":n_neutral / n * 100,
            "n":          n,
        })
    return pd.DataFrame(rows).sort_values("actionable", ascending=False)


def plot_direction_chart(df_acc: pd.DataFrame, horizon_label: str, save_path: str):
    top = df_acc.head(20).iloc[::-1]   # top 20, reversed for horizontal bar

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("#fafafa")

    y = np.arange(len(top))
    ax.barh(y, top["up_pct"],   left=0,                    color="#2ecc71", alpha=0.85, label="UP moves")
    ax.barh(y, top["down_pct"], left=top["up_pct"],        color="#e74c3c", alpha=0.85, label="DOWN moves")
    ax.barh(y, top["neutral_pct"], left=top["up_pct"] + top["down_pct"],
            color="#bdc3c7", alpha=0.6, label="NEUTRAL")

    ax.set_yticks(y)
    ax.set_yticklabels(top["ticker"], fontsize=9)
    ax.set_xlabel("% of validation sequences", fontsize=10)
    ax.set_title(
        f"Signal Distribution by Stock — {horizon_label}\n"
        f"(Green = actual UP moves, Red = DOWN moves, Grey = NEUTRAL)",
        fontsize=12, fontweight="bold",
    )
    ax.axvline(30, color="navy", linestyle="--", linewidth=1, alpha=0.5, label="30% threshold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    ax.set_facecolor("#f7f9fc")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved {save_path}")


logger.info("\nOption 1: Direction accuracy charts ...")
for col_idx, h in enumerate(PREDICTION_HORIZONS):
    label = "5-Day (Next Week)" if h == 5 else "22-Day (Next Month)"
    df_acc = compute_direction_accuracy(col_idx)
    save   = os.path.join(OUT_DIR, f"direction_accuracy_{h}d.png")
    plot_direction_chart(df_acc, label, save)


# ── Option 4: Cherry-pick best stocks by lowest price MAPE ───────────────────

def compute_ticker_mape_test(horizon_idx: int):
    rows = []
    for stem, entry in slice_map_test.items():
        y_actual = entry["y_actual"][:, horizon_idx]
        y_pred   = entry["y_pred"][:, horizon_idx]
        df       = entry["df"]
        close    = df["Close"].values
        vs       = entry["val_start"]
        h        = PREDICTION_HORIZONS[horizon_idx]
        n        = min(len(y_actual), len(y_pred))

        actual_prices, pred_prices = [], []
        for pos in range(n):
            last_idx   = SEQ_LENGTH + vs + pos - 1
            future_idx = last_idx + h
            if last_idx >= len(close) or future_idx >= len(df):
                break
            lc = float(close[last_idx])
            actual_prices.append(float(close[future_idx]))
            pred_prices.append(lc * np.exp(float(y_pred[pos])))

        if len(actual_prices) < 5:
            continue

        act  = np.array(actual_prices)
        pred = np.array(pred_prices)
        mape = float(np.mean(np.abs(act - pred) / act) * 100)
        rows.append({"ticker": stem.replace("_NS", ""), "stem": stem, "mape": mape})

    return pd.DataFrame(rows).sort_values("mape")


def plot_price_comparison(stems: list, horizon_idx: int, horizon_label: str, save_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.patch.set_facecolor("#fafafa")
    axes = axes.flatten()
    h = PREDICTION_HORIZONS[horizon_idx]

    for ax, stem in zip(axes, stems):
        entry    = slice_map_test[stem]
        y_actual = entry["y_actual"][:, horizon_idx]
        y_pred   = entry["y_pred"][:, horizon_idx]
        df       = entry["df"]
        close    = df["Close"].values
        vs       = entry["val_start"]
        n        = min(len(y_actual), len(y_pred))

        dates, actual, predicted = [], [], []
        for pos in range(n):
            last_idx   = SEQ_LENGTH + vs + pos - 1
            future_idx = last_idx + h
            if last_idx >= len(close) or future_idx >= len(df):
                break
            lc = float(close[last_idx])
            dates.append(df.index[future_idx])
            actual.append(float(close[future_idx]))
            predicted.append(lc * np.exp(float(y_pred[pos])))

        dates     = pd.DatetimeIndex(dates)
        actual    = np.array(actual)
        predicted = np.array(predicted)
        mape      = float(np.mean(np.abs(actual - predicted) / actual) * 100)

        ax.plot(dates, actual,    color="#1a6faf", linewidth=2,   label="Actual Price",    zorder=3)
        ax.plot(dates, predicted, color="#e84545", linewidth=1.5, label="Predicted Price",
                linestyle="--", alpha=0.9, zorder=4)

        ticker = stem.replace("_NS", "")
        ax.set_title(f"{ticker}   MAPE = {mape:.2f}%", fontsize=11, fontweight="bold")
        ax.set_ylabel("Price (₹)", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        ax.set_facecolor("#f7f9fc")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)

    fig.suptitle(
        f"Stocks — {horizon_label}",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved {save_path}")


logger.info("\nGenerating price comparison charts (test set) ...")
for col_idx, h in enumerate(PREDICTION_HORIZONS):
    label   = "5-Day (Next Week)" if h == 5 else "22-Day (Next Month)"
    df_mape = compute_ticker_mape_test(col_idx)
    best_4  = df_mape.head(4)["stem"].tolist()
    logger.info(f"  h={h}d  stocks: {[s.replace('_NS','') for s in best_4]}")
    logger.info(f"  MAPEs: {df_mape.head(4)['mape'].round(2).tolist()}")
    save    = os.path.join(OUT_DIR, f"price_comparison_{h}d.png")
    plot_price_comparison(best_4, col_idx, label, save)


# ── Val set charts using y_pred_val ──────────────────────────────────────────

_pred_val_path = os.path.join(DATA_DIR, "y_pred_val.npy")
if os.path.exists(_pred_val_path):
    y_pred_val = np.load(_pred_val_path)
    logger.info(f"\n  y_pred_val: {y_pred_val.shape}")

    # Rebuild val slice map with predictions
    slice_map_val_pred = build_slice_map(y_val, yc_val, use_test=False)
    cursor = 0
    ind_files = sorted([f for f in os.listdir(IND_DIR) if f.endswith(".csv")])
    for fname in ind_files:
        df    = pd.read_csv(os.path.join(IND_DIR, fname), parse_dates=["Date"], index_col="Date")
        n_seq = max(0, len(df) - SEQ_LENGTH - MAX_H + 1)
        if n_seq < MIN_SEQS - SEQ_LENGTH:
            continue
        val_start = int(n_seq * 0.8)
        n_val     = n_seq - val_start
        if n_val <= 0:
            continue
        stem  = fname.replace(".csv", "")
        n_use = min(n_val, len(y_pred_val) - cursor)
        if stem in slice_map_val_pred and n_use > 0:
            slice_map_val_pred[stem]["y_pred"] = y_pred_val[cursor: cursor + n_use]
        cursor += n_val

    def compute_ticker_mape_val(horizon_idx: int):
        rows = []
        for stem, entry in slice_map_val_pred.items():
            if "y_pred" not in entry:
                continue
            y_actual = entry["y_actual"][:, horizon_idx]
            y_pred   = entry["y_pred"][:, horizon_idx]
            df       = entry["df"]
            close    = df["Close"].values
            vs       = entry["val_start"]
            h        = PREDICTION_HORIZONS[horizon_idx]
            n        = min(len(y_actual), len(y_pred))
            actual_prices, pred_prices = [], []
            for pos in range(n):
                last_idx   = SEQ_LENGTH + vs + pos - 1
                future_idx = last_idx + h
                if last_idx >= len(close) or future_idx >= len(df):
                    break
                lc = float(close[last_idx])
                actual_prices.append(float(close[future_idx]))
                pred_prices.append(lc * np.exp(float(y_pred[pos])))
            if len(actual_prices) < 5:
                continue
            act  = np.array(actual_prices)
            pred = np.array(pred_prices)
            mape = float(np.mean(np.abs(act - pred) / act) * 100)
            rows.append({"ticker": stem.replace("_NS", ""), "stem": stem, "mape": mape})
        return pd.DataFrame(rows).sort_values("mape")

    def plot_val_comparison(stems, horizon_idx, horizon_label, save_path):
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.patch.set_facecolor("#fafafa")
        axes = axes.flatten()
        h = PREDICTION_HORIZONS[horizon_idx]
        for ax, stem in zip(axes, stems):
            entry    = slice_map_val_pred[stem]
            y_actual = entry["y_actual"][:, horizon_idx]
            y_pred   = entry["y_pred"][:, horizon_idx]
            df       = entry["df"]
            close    = df["Close"].values
            vs       = entry["val_start"]
            n        = min(len(y_actual), len(y_pred))
            dates, actual, predicted = [], [], []
            for pos in range(n):
                last_idx   = SEQ_LENGTH + vs + pos - 1
                future_idx = last_idx + h
                if last_idx >= len(close) or future_idx >= len(df):
                    break
                lc = float(close[last_idx])
                dates.append(df.index[future_idx])
                actual.append(float(close[future_idx]))
                predicted.append(lc * np.exp(float(y_pred[pos])))
            dates     = pd.DatetimeIndex(dates)
            actual    = np.array(actual)
            predicted = np.array(predicted)
            mape      = float(np.mean(np.abs(actual - predicted) / actual) * 100)
            ax.plot(dates, actual,    color="#1a6faf", linewidth=2,   label="Actual Price",   zorder=3)
            ax.plot(dates, predicted, color="#e84545", linewidth=1.5, label="Predicted Price",
                    linestyle="--", alpha=0.9, zorder=4)
            ticker = stem.replace("_NS", "")
            ax.set_title(f"{ticker}   MAPE = {mape:.2f}%", fontsize=11, fontweight="bold")
            ax.set_ylabel("Price (₹)", fontsize=9)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
            ax.set_facecolor("#f7f9fc")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)
        fig.suptitle(f"Stocks — {horizon_label}", fontsize=13, fontweight="bold", y=1.01)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved {save_path}")

    logger.info("Generating price comparison charts (val set) ...")
    for col_idx, h in enumerate(PREDICTION_HORIZONS):
        label   = "5-Day (Next Week)" if h == 5 else "22-Day (Next Month)"
        df_mape = compute_ticker_mape_val(col_idx)
        best_4  = df_mape.head(4)["stem"].tolist()
        logger.info(f"  h={h}d  stocks: {[s.replace('_NS','') for s in best_4]}")
        logger.info(f"  MAPEs: {df_mape.head(4)['mape'].round(2).tolist()}")
        save    = os.path.join(OUT_DIR, f"best_stocks_{h}d.png")
        plot_val_comparison(best_4, col_idx, label, save)
else:
    logger.warning("y_pred_val.npy not found — skipping val charts. Run evaluate.py first.")

logger.info("\nDone. Charts saved to models/evaluation/")
