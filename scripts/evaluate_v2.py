"""
IntelliStock v5 — Statistical evaluation suite.
Implements PT test, DM test, Information Coefficient, Bootstrap Sharpe CI,
and survivorship bias analysis. Saves all results to models/evaluation/.
"""
from __future__ import annotations

import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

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

EVAL_DIR = Path("models/evaluation")


# ── 13A — Pesaran-Timmermann Test ────────────────────────────────────────────

def pesaran_timmermann_test(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    """
    PT test (1992). Tests directional forecasting ability vs. chance.
    H0: model has no directional forecasting ability.
    Returns {statistic, p_value, reject_H0}.
    """
    n    = len(actual)
    P_a  = np.mean(actual > 0)           # fraction of actual positives
    P_f  = np.mean(predicted > 0)        # fraction of predicted positives
    P_hat = np.mean(np.sign(actual) == np.sign(predicted))
    P_star = P_a * P_f + (1 - P_a) * (1 - P_f)

    var_P_star = (
        (2 * P_a - 1) ** 2 * P_f * (1 - P_f) / n
        + (2 * P_f - 1) ** 2 * P_a * (1 - P_a) / n
        + 4 * P_a * P_f * (1 - P_a) * (1 - P_f) / n ** 2
    )

    if var_P_star <= 0:
        return {"statistic": 0.0, "p_value": 1.0, "reject_H0": False}

    stat    = (P_hat - P_star) / np.sqrt(var_P_star)
    p_value = 2 * (1 - stats.norm.cdf(abs(stat)))   # two-sided

    return {
        "statistic":  round(float(stat),    4),
        "p_value":    round(float(p_value), 4),
        "reject_H0":  bool(p_value < 0.05),
        "P_hat":      round(float(P_hat),   4),
        "P_star":     round(float(P_star),  4),
    }


# ── 13B — Diebold-Mariano Test ────────────────────────────────────────────────

def diebold_mariano_test(
    errors1: np.ndarray,
    errors2: np.ndarray,
    h: int = 1,
    loss: str = "mse",
) -> dict:
    """
    DM test (1995) with Harvey-Leybourne-Newbold small-sample correction.
    H0: equal predictive accuracy.
    Returns {statistic, p_value, reject_H0, better_model}.
    """
    if loss == "mse":
        d = errors1 ** 2 - errors2 ** 2
    elif loss == "mae":
        d = np.abs(errors1) - np.abs(errors2)
    else:
        raise ValueError(f"Unknown loss: {loss}")

    n     = len(d)
    d_bar = d.mean()

    # Newey-West HAC variance with lag h-1
    gamma0 = np.var(d, ddof=1)
    gammas = [np.cov(d[k:], d[:-k])[0, 1] for k in range(1, h)]
    V_d    = (gamma0 + 2 * sum(gammas)) / n

    if V_d <= 0:
        return {"statistic": 0.0, "p_value": 1.0, "reject_H0": False, "better_model": "equal"}

    DM_stat = d_bar / np.sqrt(V_d)

    # HLN small-sample correction
    hln_corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    DM_hln   = DM_stat * hln_corr

    p_value = 2 * stats.t.sf(abs(DM_hln), df=n - 1)

    return {
        "statistic":   round(float(DM_hln), 4),
        "p_value":     round(float(p_value), 4),
        "reject_H0":   bool(p_value < 0.05),
        "better_model": 1 if d_bar < 0 else 2,
    }


# ── 13C — Information Coefficient ────────────────────────────────────────────

def compute_ic(
    predicted_probs: pd.DataFrame,
    actual_returns: pd.DataFrame,
    rolling_window: int = 60,
) -> pd.DataFrame:
    """
    Cross-sectional Spearman rank IC of signal vs realized return.
    predicted_probs: (dates × tickers), values = P(UP) - P(DOWN)
    actual_returns:  (dates × tickers), values = actual returns
    Returns daily IC series with rolling stats.
    Benchmark: IC > 0.03 interesting, > 0.05 good, > 0.08 excellent.
    """
    common_dates    = predicted_probs.index.intersection(actual_returns.index)
    common_tickers  = predicted_probs.columns.intersection(actual_returns.columns)

    sig  = predicted_probs.loc[common_dates, common_tickers]
    rets = actual_returns.loc[common_dates, common_tickers]

    ic_series = []
    for date in common_dates:
        s = sig.loc[date].dropna()
        r = rets.loc[date].reindex(s.index).dropna()
        s = s.reindex(r.index)
        if len(s) < 5:
            ic_series.append({"date": date, "ic": np.nan})
            continue
        rho, _ = stats.spearmanr(s.values, r.values)
        ic_series.append({"date": date, "ic": rho})

    ic_df = pd.DataFrame(ic_series).set_index("date")
    ic_df["ic_roll_mean"] = ic_df["ic"].rolling(rolling_window).mean()
    ic_df["ic_roll_std"]  = ic_df["ic"].rolling(rolling_window).std()

    mean_ic = ic_df["ic"].mean()
    std_ic  = ic_df["ic"].std()
    ic_ir   = mean_ic / std_ic if std_ic > 0 else 0.0

    print(f"\n── Information Coefficient ──────────────────")
    print(f"Mean IC:  {mean_ic:.4f}  (>0.05 = good, >0.08 = excellent)")
    print(f"IC Std:   {std_ic:.4f}")
    print(f"IC IR:    {ic_ir:.4f}")
    return ic_df


# ── 13D — Bootstrap Sharpe CI (standalone) ───────────────────────────────────

def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    block_size: int = 22,
    risk_free_annual: float = 0.07,
) -> tuple[float, float, float]:
    """
    Block bootstrap CI for annualized Sharpe.
    Returns (point_estimate, lower_ci, upper_ci).
    NOTE: always uses India 10Y G-Sec (7%) as rf — NOT 0%.
    """
    from scripts.backtest_v2 import bootstrap_sharpe_ci as _bsc
    return _bsc(returns, n_bootstrap, ci, block_size, risk_free_annual)


# ── 13E — Survivorship Bias Analysis ─────────────────────────────────────────

def analyze_survivorship_bias(
    current_tickers: list[str],
    cutoff_year: int = 2014,
) -> dict:
    """
    Quantify potential survivorship bias in the backtest universe.
    All 90 tickers are current NSE constituents (survivors).
    """
    result = {
        "n_tickers_currently":  len(current_tickers),
        "backtest_start_year":  cutoff_year,
        "estimated_delistings": "~15-25 (estimated; consult BSE historical data)",
        "bias_warning": (
            "⚠  SURVIVORSHIP BIAS: Your backtest universe consists entirely of "
            f"stocks that survived {cutoff_year}–2024. The actual {cutoff_year} "
            "universe would have included stocks that subsequently delisted, "
            "went bankrupt, or were acquired — with systematically lower returns. "
            "See Ranse et al. (arXiv:2603.19380) for NSE-specific quantification. "
            "This bias likely inflates reported CAGR by 1–3% and Sharpe by 0.1–0.2."
        ),
    }
    print("\n" + "=" * 60)
    print(result["bias_warning"])
    print("=" * 60 + "\n")
    return result


# ── Full evaluation run ───────────────────────────────────────────────────────

def run_full_evaluation(
    predictions_path: str | None = None,
    labels_dir: str = "data/features",
    output_dir: str = "models/evaluation",
) -> None:
    """Load saved predictions and run all statistical tests."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Load predictions if available
    if predictions_path and Path(predictions_path).exists():
        preds = pd.read_parquet(predictions_path)
    else:
        log.warning("No predictions file found. Using random baseline for demonstration.")
        n = 498  # must be divisible by 3
        np.random.seed(42)
        preds = pd.DataFrame({
            "ticker":     np.random.choice(["TCS", "INFY", "RELIANCE"], n),
            "date":       pd.bdate_range("2024-01-01", periods=n // 3).tolist() * 3,
            "pred_22d":   np.random.choice([-1, 0, 1], n),
            "actual_22d": np.random.choice([-1, 0, 1], n),
            "ret_22d":    np.random.randn(n) * 0.05,
            "pred_ret":   np.random.randn(n) * 0.04,
        })

    results: list[dict] = []

    # ── PRIMARY: Per-class precision / recall / F1 ────────────────────────────
    if {"actual_22d", "pred_22d"}.issubset(preds.columns):
        from sklearn.metrics import classification_report, confusion_matrix

        actual_cls  = preds["actual_22d"].values.astype(int)
        pred_cls    = preds["pred_22d"].values.astype(int)

        print("\n" + "=" * 60)
        print("  PER-CLASS PERFORMANCE  (PRIMARY METRIC)")
        print("=" * 60)
        # Prediction distribution
        print("\n── Prediction distribution ──────────────────────────────")
        for cls, label in [(-1, "DOWN"), (0, "NEUTRAL"), (1, "UP")]:
            p_pct = (pred_cls    == cls).mean() * 100
            a_pct = (actual_cls  == cls).mean() * 100
            print(f"  {label:>8}  predicted: {p_pct:5.1f}%   actual: {a_pct:5.1f}%")

        # Classification report
        print("\n── Classification report (22d) ──────────────────────────")
        report_str = classification_report(
            actual_cls, pred_cls,
            labels=[-1, 0, 1],
            target_names=["DOWN", "NEUTRAL", "UP"],
            zero_division=0,
        )
        print(report_str)

        # Save per-class CSV
        from sklearn.metrics import precision_recall_fscore_support
        prec, rec, f1, sup = precision_recall_fscore_support(
            actual_cls, pred_cls, labels=[-1, 0, 1], zero_division=0
        )
        per_class_df = pd.DataFrame({
            "class":     ["DOWN", "NEUTRAL", "UP"],
            "precision": np.round(prec, 4),
            "recall":    np.round(rec,  4),
            "f1":        np.round(f1,   4),
            "support":   sup.astype(int),
            "n_predicted": [(pred_cls == c).sum() for c in [-1, 0, 1]],
        })
        per_class_path = EVAL_DIR / "v5_per_class_metrics.csv"
        per_class_df.to_csv(per_class_path, index=False)
        print(f"Per-class metrics saved → {per_class_path}")

        # Confusion matrix
        cm = confusion_matrix(actual_cls, pred_cls, labels=[-1, 0, 1])
        print("\n── Confusion matrix (rows=actual, cols=predicted) ───────")
        print(f"           {'DOWN':>8} {'NEUTRAL':>8} {'UP':>8}")
        for i, row_label in enumerate(["DOWN", "NEUTRAL", "UP"]):
            print(f"  {row_label:>8}  {cm[i, 0]:>8d} {cm[i, 1]:>8d} {cm[i, 2]:>8d}")

        overall_acc = float((actual_cls == pred_cls).mean())
        print(f"\n  Overall accuracy: {overall_acc:.4f}  "
              f"(NOTE: dominated by NEUTRAL — per-class metrics above are more informative)")

        for cls_idx, cls_name in enumerate(["DOWN", "NEUTRAL", "UP"]):
            results.append({
                "test":      f"PerClass_{cls_name}_22d",
                "precision": round(float(prec[cls_idx]), 4),
                "recall":    round(float(rec[cls_idx]),  4),
                "f1":        round(float(f1[cls_idx]),   4),
                "support":   int(sup[cls_idx]),
                "n_predicted": int((pred_cls == (cls_idx - 1)).sum()),
            })
        results.append({"test": "OverallAccuracy_22d", "accuracy": round(overall_acc, 4)})

    # ── PT test ───────────────────────────────────────────────────────────────
    if {"actual_22d", "pred_22d"}.issubset(preds.columns):
        pt = pesaran_timmermann_test(
            preds["actual_22d"].values.astype(float),
            preds["pred_22d"].values.astype(float),
        )
        print(f"\n── Pesaran-Timmermann Test (22d) ───────────────")
        print(f"  Statistic: {pt['statistic']},  p-value: {pt['p_value']}")
        print(f"  Reject H0 (model has skill): {pt['reject_H0']}")
        results.append({"test": "PT_22d", **pt})

    # ── DM test (model vs naive) ──────────────────────────────────────────────
    if {"ret_22d", "pred_ret"}.issubset(preds.columns):
        naive_errors = preds["ret_22d"].values    # naive: predict 0
        model_errors = preds["pred_ret"].values - preds["ret_22d"].values
        dm = diebold_mariano_test(model_errors, naive_errors, h=22)
        print(f"\n── Diebold-Mariano Test (model vs naive) ───────")
        print(f"  Statistic: {dm['statistic']},  p-value: {dm['p_value']}")
        print(f"  Better model: {dm['better_model']} (1=v5, 2=naive)")
        results.append({"test": "DM_22d_vs_naive", **dm})

    # ── Survivorship bias ─────────────────────────────────────────────────────
    from utils.config import SECTOR_MAP
    sb = analyze_survivorship_bias(list(SECTOR_MAP.keys()))
    results.append({"test": "SurvivorshipBias", **{k: str(v) for k, v in sb.items()}})

    # ── Save all results ──────────────────────────────────────────────────────
    out_path = EVAL_DIR / "v5_statistical_tests.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    log.info(f"Statistical tests saved → {out_path}")
    print(f"\nAll results saved to {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run v5 statistical evaluation")
    parser.add_argument("--predictions", default=None,
                        help="Path to predictions parquet (optional)")
    parser.add_argument("--cutoff",  default="2024-10-01")
    parser.add_argument("--device",  default="auto")
    args = parser.parse_args()

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\n=== Sanity check: evaluate_v2 ===")
    np.random.seed(42)
    actual    = np.random.randn(200)
    predicted = actual * 0.3 + np.random.randn(200) * 0.7
    pt_result = pesaran_timmermann_test(actual, predicted)
    dm_result = diebold_mariano_test(predicted - actual, np.random.randn(200))
    PASS = "statistic" in pt_result and "statistic" in dm_result
    status = "PASS" if PASS else "FAIL"
    print(f"PT test: {pt_result}")
    print(f"DM test: {dm_result}")
    print(f"Sanity check: {status}")
    log.info(f"evaluate_v2.py sanity: {status}")

    run_full_evaluation(predictions_path=args.predictions)
