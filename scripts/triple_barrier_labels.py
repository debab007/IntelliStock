"""
Triple-barrier labeling for IntelliStock v5.
Replaces fixed-horizon percentile labels with volatility-scaled barriers
as described by López de Prado (2018, Ch. 3).
"""
import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# ── Logging ───────────────────────────────────────────────────────────────────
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


# ── Core functions ────────────────────────────────────────────────────────────

def compute_daily_volatility(close: pd.Series, span: int = 22) -> pd.Series:
    """EWM std of log-returns, annualized."""
    log_ret = np.log(close / close.shift(1))
    ewm_std = log_ret.ewm(span=span, min_periods=span).std()
    return ewm_std * np.sqrt(252)


def get_triple_barrier_labels(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    sigma: pd.Series,
    horizon: int,
    pt_sl: tuple = (2.0, 2.0),
) -> pd.DataFrame:
    """
    Returns df with [t1 (vertical barrier date), label, ret].
    label: 1=UP, -1=DOWN, 0=NEUTRAL/timeout.
    Uses only data available before each event date (no leakage).
    """
    pt_mult, sl_mult = pt_sl
    records = []

    for t in close.index:
        sigma_t = sigma.loc[t]
        if pd.isna(sigma_t) or sigma_t == 0:
            continue

        # Forward window
        fut_idx = close.index[close.index > t]
        if len(fut_idx) < horizon:
            continue
        fut_idx = fut_idx[:horizon]
        t1 = fut_idx[-1]  # vertical barrier date

        c0 = close.loc[t]
        scale = sigma_t * np.sqrt(horizon / 252)
        upper = c0 * np.exp(pt_mult * scale)
        lower = c0 * np.exp(-sl_mult * scale)

        label = 0
        exit_date = t1
        for fdate in fut_idx:
            h_val = high.loc[fdate] if fdate in high.index else np.nan
            l_val = low.loc[fdate]  if fdate in low.index  else np.nan
            if pd.isna(h_val) or pd.isna(l_val):
                continue
            touched_up   = h_val >= upper
            touched_down = l_val <= lower
            if touched_up and touched_down:
                # Both touched same bar — assign by close
                label = 1 if close.loc[fdate] >= c0 else -1
                exit_date = fdate
                break
            elif touched_up:
                label = 1
                exit_date = fdate
                break
            elif touched_down:
                label = -1
                exit_date = fdate
                break

        ret = np.log(close.loc[exit_date] / c0) if exit_date in close.index else np.nan
        records.append({
            "date": t,
            "t1": t1,
            "label": label,
            "ret": ret,
            "sigma_t": sigma_t,
            "upper": upper,
            "lower": lower,
        })

    if not records:
        return pd.DataFrame(columns=["t1", "label", "ret", "sigma_t", "upper", "lower"])
    return pd.DataFrame(records).set_index("date")


def build_all_labels(
    tickers: list,
    data_dir: str = "data/raw",
    output_dir: str = "data/features",
    cutoff_date: str = "2024-10-01",
) -> None:
    """Main entry point. Processes all tickers, saves parquets."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for ticker in tqdm(tickers, desc="Triple-barrier labels"):
        # Try both filename conventions
        candidates = [
            os.path.join(data_dir, f"{ticker}.parquet"),
            os.path.join(data_dir, f"{ticker}_NS.parquet"),
            os.path.join("data/indicators", f"{ticker}_NS.csv"),
            os.path.join("data/indicators", f"{ticker}.csv"),
        ]
        df = None
        for path in candidates:
            if os.path.exists(path):
                df = (pd.read_parquet(path) if path.endswith(".parquet")
                      else pd.read_csv(path, index_col=0, parse_dates=True))
                break
        if df is None:
            log.warning(f"[{ticker}] No data file found, skipping.")
            continue

        # Normalise index
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        required = {"Close", "High", "Low"}
        if not required.issubset(df.columns):
            log.warning(f"[{ticker}] Missing columns {required - set(df.columns)}, skipping.")
            continue

        close = df["Close"].astype(float)
        high  = df["High"].astype(float)
        low   = df["Low"].astype(float)
        sigma = compute_daily_volatility(close)

        # Compute labels for both horizons
        lbl5  = get_triple_barrier_labels(close, high, low, sigma, horizon=5,
                                          pt_sl=(2.0, 2.0))
        lbl22 = get_triple_barrier_labels(close, high, low, sigma, horizon=22,
                                          pt_sl=(1.5, 1.5))

        if lbl5.empty or lbl22.empty:
            log.warning(f"[{ticker}] Empty labels (insufficient data), skipping.")
            continue

        out = lbl5[["label", "ret", "sigma_t", "upper", "lower"]].rename(columns={
            "label": "label_5d", "ret": "ret_5d",
            "upper": "upper_5d", "lower": "lower_5d",
        })
        out = out.join(lbl22[["label", "ret", "upper", "lower"]].rename(columns={
            "label": "label_22d", "ret": "ret_22d",
            "upper": "upper_22d", "lower": "lower_22d",
        }), how="inner")
        out["ticker"] = ticker

        out_path = os.path.join(output_dir, f"{ticker}_labels.parquet")
        out.to_parquet(out_path)
        log.info(f"[{ticker}] Labels saved → {out_path} ({len(out)} rows)")


def build_balanced_labels(
    tickers: list,
    data_dir: str = "data/indicators",
    output_dir: str = "data/features",
    target_dist: tuple = (0.30, 0.40, 0.30),   # DOWN / NEUTRAL / UP
    pt_sl_candidates: tuple = ((0.75, 0.75), (1.0, 1.0), (1.25, 1.25)),
    horizon: int = 22,
) -> tuple[tuple, dict]:
    """
    Try multiple pt_sl values for the 22d horizon, report class distributions,
    pick the one closest to target_dist (DOWN/NEUTRAL/UP).

    Does NOT overwrite existing labels. Saves as {ticker}_labels_balanced.parquet.
    Returns (best_pt_sl, distribution_report).

    Usage:
        best, report = build_balanced_labels(tickers)
        # then retrain with balanced labels:
        # python scripts/train_v5.py --seed 42 --epochs 50
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    target = np.array(target_dist)  # [DOWN%, NEUTRAL%, UP%]

    # Sample up to 5 tickers for the distribution survey (fast)
    sample_tickers = tickers[:5] if len(tickers) >= 5 else tickers

    dist_report: dict[tuple, dict] = {}
    for pt_sl in pt_sl_candidates:
        all_labels = []
        for ticker in sample_tickers:
            candidates = [
                os.path.join(data_dir, f"{ticker}_NS.csv"),
                os.path.join(data_dir, f"{ticker}.csv"),
            ]
            df = None
            for path in candidates:
                if os.path.exists(path):
                    df = pd.read_csv(path, index_col=0, parse_dates=True)
                    break
            if df is None or not {"Close", "High", "Low"}.issubset(df.columns):
                continue
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            close = df["Close"].astype(float)
            high  = df["High"].astype(float)
            low   = df["Low"].astype(float)
            sigma = compute_daily_volatility(close)
            lbl = get_triple_barrier_labels(close, high, low, sigma,
                                            horizon=horizon, pt_sl=pt_sl)
            if not lbl.empty:
                all_labels.extend(lbl["label"].values.tolist())

        if not all_labels:
            continue

        arr  = np.array(all_labels)
        n    = len(arr)
        dist = np.array([(arr == -1).mean(), (arr == 0).mean(), (arr == 1).mean()])
        dist_report[pt_sl] = {
            "DOWN":    round(float(dist[0]) * 100, 1),
            "NEUTRAL": round(float(dist[1]) * 100, 1),
            "UP":      round(float(dist[2]) * 100, 1),
            "n":       n,
            "error_to_target": round(float(np.abs(dist - target).sum()), 4),
        }

    if not dist_report:
        log.error("build_balanced_labels: no data found.")
        return pt_sl_candidates[1], {}

    print("\n── pt_sl distribution survey (22d horizon) ──────────────────")
    print(f"  Target: DOWN={target[0]*100:.0f}%  NEUTRAL={target[1]*100:.0f}%  UP={target[2]*100:.0f}%")
    print(f"{'pt_sl':>12}  {'DOWN%':>8} {'NEUT%':>8} {'UP%':>8}  {'err_to_target':>14}")
    best_pt_sl = min(dist_report, key=lambda k: dist_report[k]["error_to_target"])
    for k, v in sorted(dist_report.items(), key=lambda x: x[1]["error_to_target"]):
        marker = "  ← BEST" if k == best_pt_sl else ""
        print(f"  {str(k):>10}  {v['DOWN']:>7.1f}% {v['NEUTRAL']:>7.1f}% {v['UP']:>7.1f}%  "
              f"{v['error_to_target']:>14.4f}{marker}")

    print(f"\n★  Best pt_sl = {best_pt_sl}  (sum |dist - target| = "
          f"{dist_report[best_pt_sl]['error_to_target']:.4f})")

    # Now generate balanced labels for ALL tickers using best_pt_sl
    log.info(f"Generating balanced labels with pt_sl={best_pt_sl} for {len(tickers)} tickers …")
    saved, skipped = 0, 0
    for ticker in tqdm(tickers, desc="Balanced labels"):
        candidates = [
            os.path.join(data_dir, f"{ticker}_NS.csv"),
            os.path.join(data_dir, f"{ticker}.csv"),
        ]
        df = None
        for path in candidates:
            if os.path.exists(path):
                df = pd.read_csv(path, index_col=0, parse_dates=True)
                break
        if df is None or not {"Close", "High", "Low"}.issubset(df.columns):
            skipped += 1
            continue

        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        close = df["Close"].astype(float)
        high  = df["High"].astype(float)
        low   = df["Low"].astype(float)
        sigma = compute_daily_volatility(close)

        lbl5  = get_triple_barrier_labels(close, high, low, sigma,
                                          horizon=5,  pt_sl=best_pt_sl)
        lbl22 = get_triple_barrier_labels(close, high, low, sigma,
                                          horizon=horizon, pt_sl=best_pt_sl)
        if lbl5.empty or lbl22.empty:
            skipped += 1
            continue

        out = lbl5[["label", "ret", "sigma_t", "upper", "lower"]].rename(columns={
            "label": "label_5d", "ret": "ret_5d",
            "upper": "upper_5d", "lower": "lower_5d",
        })
        out = out.join(lbl22[["label", "ret", "upper", "lower"]].rename(columns={
            "label": "label_22d", "ret": "ret_22d",
            "upper": "upper_22d", "lower": "lower_22d",
        }), how="inner")
        out["ticker"] = ticker

        out_path = os.path.join(output_dir, f"{ticker}_labels_balanced.parquet")
        out.to_parquet(out_path)
        saved += 1

    log.info(f"Balanced labels: {saved} saved, {skipped} skipped → {output_dir}")
    print(f"\nBalanced labels saved: {saved} tickers → data/features/{{ticker}}_labels_balanced.parquet")
    return best_pt_sl, dist_report


def compare_label_distributions(
    old_labels: pd.DataFrame,
    new_labels: pd.DataFrame,
) -> None:
    """Print class balance statistics side-by-side for verification."""
    for col in ["label_5d", "label_22d"]:
        if col not in old_labels.columns or col not in new_labels.columns:
            continue
        print(f"\n── {col} ────────────────────────────────")
        print(f"{'Class':<10} {'Old %':>8} {'New %':>8}")
        for cls in [-1, 0, 1]:
            old_pct = (old_labels[col] == cls).mean() * 100
            new_pct = (new_labels[col] == cls).mean() * 100
            print(f"{cls:<10} {old_pct:>7.1f}% {new_pct:>7.1f}%")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _get_all_tickers() -> list:
    """Return all tickers from the indicators directory."""
    ind_dir = Path("data/indicators")
    if not ind_dir.exists():
        return []
    names = [p.stem.replace("_NS", "") for p in ind_dir.glob("*_NS.csv")]
    return sorted(set(names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build triple-barrier labels")
    parser.add_argument("--tickers", nargs="+", default=["all"],
                        help="Ticker list or 'all'")
    parser.add_argument("--data-dir",  default="data/indicators")
    parser.add_argument("--output-dir", default="data/features")
    parser.add_argument("--cutoff", default="2024-10-01")
    parser.add_argument("--balanced", action="store_true",
                        help="Run build_balanced_labels() — sweeps pt_sl to find "
                             "closest to 30/40/30 class distribution, saves "
                             "*_labels_balanced.parquet (does NOT overwrite originals)")
    args = parser.parse_args()

    tickers = _get_all_tickers() if args.tickers == ["all"] else args.tickers

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\n=== Sanity check: single-ticker triple-barrier ===")
    ind_dir = Path("data/indicators")
    test_files = list(ind_dir.glob("*_NS.csv"))
    PASS = False
    if test_files:
        df_test = pd.read_csv(test_files[0], index_col=0, parse_dates=True).sort_index()
        if {"Close", "High", "Low"}.issubset(df_test.columns):
            s = compute_daily_volatility(df_test["Close"].astype(float))
            lbl = get_triple_barrier_labels(
                df_test["Close"].astype(float),
                df_test["High"].astype(float),
                df_test["Low"].astype(float),
                s, horizon=5,
            )
            counts = lbl["label"].value_counts()
            print(f"Label distribution (5d): {counts.to_dict()}")
            PASS = len(lbl) > 0
    status = "PASS" if PASS else "FAIL"
    print(f"Sanity check: {status}")
    log.info(f"triple_barrier_labels.py sanity: {status}")

    if args.balanced:
        print("\n=== Building balanced labels (pt_sl sweep) ===")
        best_pt_sl, report = build_balanced_labels(
            tickers,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
        )
        print(f"\nDone. Balanced labels use pt_sl={best_pt_sl}.")
        print("Next steps:")
        print("  1. Merge balanced labels into v5 sequences:")
        print("     python scripts/merge_features.py --labels balanced")
        print("  2. Retrain seed 42 and compare UP/DOWN recall:")
        print("     python scripts/train_v5.py --seed 42 --epochs 50 --mode train --compare")
    else:
        build_all_labels(tickers, data_dir=args.data_dir,
                         output_dir=args.output_dir, cutoff_date=args.cutoff)
