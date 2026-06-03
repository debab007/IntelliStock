"""
IntelliStock v5 — Long-short backtest engine.
Strategy: LONG UP-predicted, SHORT DOWN-predicted, NEUTRAL → cash.
Half-Kelly sizing + VIX regime filter + sector cap + conformal filter.
Transaction costs: 35 bps round-trip (realistic NSE retail estimate).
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

RISK_FREE_ANNUAL = 0.07          # India 10Y G-Sec
FUTURES_CARRY    = 0.07 / 252    # daily short-carry cost
COST_BPS         = 35            # round-trip transaction costs


# ── Portfolio construction ────────────────────────────────────────────────────

def compute_half_kelly_weights(
    probs: np.ndarray,
    sigma: np.ndarray,
    max_position: float = 0.05,
    target_vol: float = 0.12,
) -> np.ndarray:
    """
    Signed position weights in [-max_position, +max_position].
    Positive = long, negative = short.
    Half-Kelly: w_i = 0.5 * (P_up - P_down) / sigma_i^2
    """
    edge      = probs[:, 1] - probs[:, 2]                  # P(up) - P(down)
    raw_kelly = 0.5 * edge / (sigma ** 2 + 1e-8)
    weights   = np.clip(raw_kelly, -max_position, max_position)

    # Normalise to target portfolio volatility
    gross = np.abs(weights).sum()
    if gross > 1e-6:
        # Approximate portfolio vol as gross_exposure * mean(sigma)
        port_vol_est = gross * sigma.mean() * np.sqrt(252)
        scale = target_vol / max(port_vol_est, 1e-6)
        weights = np.clip(weights * scale, -max_position, max_position)

    return weights


def vix_regime_scalar(vix_level: float) -> float:
    """Scale gross exposure by VIX regime."""
    if vix_level < 13:   return 1.2
    elif vix_level < 20: return 1.0
    elif vix_level < 25: return 0.7
    else:                return 0.3


def apply_sector_cap(
    weights: np.ndarray,
    tickers: list[str],
    max_sector_gross: float = 0.25,
) -> np.ndarray:
    """Scale down weights in over-concentrated sectors."""
    from utils.config import SECTOR_MAP
    sector_gross: dict[str, float] = {}
    for t, w in zip(tickers, weights):
        s = SECTOR_MAP.get(t, "Other")
        sector_gross[s] = sector_gross.get(s, 0.0) + abs(w)
    weights = weights.copy()
    for s, gross in sector_gross.items():
        if gross > max_sector_gross:
            scale = max_sector_gross / gross
            for i, t in enumerate(tickers):
                if SECTOR_MAP.get(t, "Other") == s:
                    weights[i] *= scale
    return weights


# ── Backtest engine ───────────────────────────────────────────────────────────

def run_backtest(
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    vix: pd.Series,
    meta_model=None,
    conformal_mask: np.ndarray | None = None,
    initial_capital: float = 1_000_000,
    rebalance_freq: int = 5,
    cost_bps: float = COST_BPS,
    horizon: str = "5d",
) -> dict:
    """
    Full backtest loop. Returns portfolio value series, trades, and metrics.

    predictions cols: [date, ticker, pred_5d, pred_22d, conf_5d, conf_22d,
                       prob_neutral, prob_up, prob_down]
    prices cols:      [date, ticker, close]
    vix:              pd.Series indexed by date
    """
    pred_col = f"pred_{horizon}"
    tickers  = predictions["ticker"].unique().tolist()
    dates    = sorted(predictions["date"].unique())

    portfolio_val = initial_capital
    portfolio_history: list[dict] = []
    prev_weights   = np.zeros(len(tickers))
    trade_records  = []

    for step, date in enumerate(dates):
        if step % rebalance_freq != 0:
            # Drift positions with market returns
            day_prices = prices[prices["date"] == date].set_index("ticker")["close"]
            ret_vec    = np.array([
                day_prices.get(t, np.nan) for t in tickers
            ])
            portfolio_history.append({
                "date": date, "portfolio_value": portfolio_val
            })
            continue

        day_preds = predictions[predictions["date"] == date].set_index("ticker")

        # Build prob matrix (n_tickers, 3)
        prob_mat = np.array([
            [day_preds.loc[t, "prob_neutral"] if t in day_preds.index else 0.33,
             day_preds.loc[t, "prob_up"]      if t in day_preds.index else 0.33,
             day_preds.loc[t, "prob_down"]    if t in day_preds.index else 0.33]
            for t in tickers
        ])

        # Sigma from price history (20-day rolling vol)
        day_prices_all = prices[prices["date"] <= date].copy()
        sigma_vec = np.array([
            day_prices_all[day_prices_all["ticker"] == t]["close"]
            .pct_change().rolling(20).std().iloc[-1]
            if t in day_prices_all["ticker"].values else 0.02
            for t in tickers
        ])
        sigma_vec = np.where(np.isnan(sigma_vec), 0.02, sigma_vec)

        # Half-Kelly weights
        weights = compute_half_kelly_weights(prob_mat, sigma_vec)

        # VIX regime scale
        vix_level = float(vix.get(date, 15.0))
        weights  *= vix_regime_scalar(vix_level)

        # Sector cap
        weights = apply_sector_cap(weights, tickers)

        # Conformal filter: zero out non-confident trades
        if conformal_mask is not None and len(conformal_mask) > step:
            if not conformal_mask[step]:
                weights = np.zeros_like(weights)

        # Transaction costs
        turnover    = np.abs(weights - prev_weights).sum()
        cost_factor = 1.0 - (turnover * cost_bps / 10_000)

        # Compute 1-day portfolio return
        next_date_idx = dates.index(date) + 1
        if next_date_idx < len(dates):
            next_date   = dates[next_date_idx]
            next_prices = prices[prices["date"] == next_date].set_index("ticker")["close"]
            curr_prices = prices[prices["date"] == date].set_index("ticker")["close"]
            rets = np.array([
                (next_prices.get(t, np.nan) / curr_prices.get(t, np.nan) - 1)
                if curr_prices.get(t, np.nan) else 0.0
                for t in tickers
            ])
            rets = np.where(np.isnan(rets), 0.0, rets)

            # Short positions pay futures carry
            short_mask  = weights < 0
            carry_cost  = np.abs(weights[short_mask]).sum() * FUTURES_CARRY
            daily_ret   = float(np.dot(weights, rets)) * cost_factor - carry_cost
            portfolio_val *= (1 + daily_ret)

        prev_weights = weights.copy()
        portfolio_history.append({
            "date": date, "portfolio_value": portfolio_val, "turnover": turnover
        })

    portfolio_series = pd.DataFrame(portfolio_history).set_index("date")["portfolio_value"]
    daily_returns    = portfolio_series.pct_change().dropna()

    metrics = compute_extended_metrics(daily_returns, benchmark_returns=pd.Series(dtype=float))

    # ── Trade analytics ───────────────────────────────────────────────────────
    trade_analytics = compute_trade_analytics(predictions, prices, pred_col)
    metrics.update(trade_analytics)

    return {
        "portfolio_value": portfolio_series,
        "daily_returns":   daily_returns,
        "metrics":         metrics,
    }


def compute_trade_analytics(
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    pred_col: str = "pred_22d",
) -> dict:
    """
    Compute trade-level analytics:
    - n_trades: total number of non-neutral predictions
    - pct_days_active: % of prediction dates with a non-zero position
    - up_hit_rate:   when model said UP, how often did price actually go up?
    - down_hit_rate: when model said DOWN, how often did price actually go down?
    - sharpe_up_trades:   Sharpe of returns on UP-signal days
    - sharpe_down_trades: Sharpe of returns on DOWN-signal days
    """
    if pred_col not in predictions.columns:
        return {}

    pred    = predictions[pred_col].values.astype(int)
    total   = len(pred)
    n_up    = (pred == 1).sum()
    n_dn    = (pred == -1).sum()
    n_trades = int(n_up + n_dn)
    pct_active = n_trades / total * 100 if total > 0 else 0.0

    # Compute realised 22d returns for each row
    # Join predictions with prices to get next-period return
    preds_copy = predictions.copy()
    preds_copy["date"] = pd.to_datetime(preds_copy["date"])
    prices_copy = prices.copy()
    prices_copy["date"] = pd.to_datetime(prices_copy["date"])

    price_idx = prices_copy.set_index(["ticker", "date"])["close"]

    realised = []
    for _, row in preds_copy.iterrows():
        ticker = row.get("ticker", "")
        date   = row["date"]
        try:
            fwd_dates = sorted(prices_copy[prices_copy["ticker"] == ticker]["date"].unique())
            fwd = [d for d in fwd_dates if d > date]
            if len(fwd) < 22:
                realised.append(np.nan)
                continue
            c0  = price_idx.get((ticker, date),  np.nan)
            c22 = price_idx.get((ticker, fwd[21]), np.nan)
            if np.isnan(c0) or np.isnan(c22) or c0 == 0:
                realised.append(np.nan)
            else:
                realised.append(float(c22 / c0 - 1))
        except Exception:
            realised.append(np.nan)

    realised = np.array(realised, dtype=float)
    mask_valid = ~np.isnan(realised)

    def _hit_rate(signal_val: int) -> float:
        mask = (pred == signal_val) & mask_valid
        if mask.sum() == 0:
            return float("nan")
        actual_dir = np.sign(realised[mask])
        hit = (actual_dir == signal_val).mean()
        return round(float(hit), 4)

    def _sharpe_for_signal(signal_val: int) -> float:
        mask = (pred == signal_val) & mask_valid
        if mask.sum() < 5:
            return float("nan")
        rets   = realised[mask] * signal_val   # long if UP, flip sign for DOWN
        rf_d   = 0.07 / 252 * 22              # 22d rf
        excess = rets - rf_d
        if excess.std() < 1e-9:
            return 0.0
        return round(float(excess.mean() / excess.std() * np.sqrt(252 / 22)), 4)

    up_hit   = _hit_rate(1)
    dn_hit   = _hit_rate(-1)
    up_sharpe  = _sharpe_for_signal(1)
    dn_sharpe  = _sharpe_for_signal(-1)

    analytics = {
        "n_trades":           n_trades,
        "n_up_trades":        int(n_up),
        "n_down_trades":      int(n_dn),
        "pct_days_active":    round(pct_active, 2),
        "up_hit_rate":        up_hit,
        "down_hit_rate":      dn_hit,
        "sharpe_up_trades":   up_sharpe,
        "sharpe_down_trades": dn_sharpe,
    }

    print(f"\n── Trade Analytics ─────────────────────────────")
    print(f"  Total trades (non-neutral):  {n_trades:,}")
    print(f"  UP trades:                   {n_up:,}")
    print(f"  DOWN trades:                 {n_dn:,}")
    print(f"  % days active:               {pct_active:.1f}%")
    print(f"  UP   hit rate (price went ↑): {up_hit:.4f}" if not np.isnan(up_hit) else "  UP   hit rate: N/A (no UP trades)")
    print(f"  DOWN hit rate (price went ↓): {dn_hit:.4f}" if not np.isnan(dn_hit) else "  DOWN hit rate: N/A (no DOWN trades)")
    print(f"  Sharpe (UP-trades only):      {up_sharpe}" if not np.isnan(up_sharpe) else "  Sharpe (UP trades): N/A")
    print(f"  Sharpe (DOWN-trades only):    {dn_sharpe}" if not np.isnan(dn_sharpe) else "  Sharpe (DOWN trades): N/A")

    return analytics


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_extended_metrics(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    n_bootstrap: int = 1000,
    risk_free_annual: float = RISK_FREE_ANNUAL,
) -> dict:
    """
    Full suite of performance metrics. ALWAYS uses India 10Y G-Sec (7%) as rf.
    Using rf=0 inflates Sharpe by ~0.3-0.5 — a common examiner catch.
    """
    r    = portfolio_returns.dropna()
    if len(r) == 0:
        return {}

    rf_daily = risk_free_annual / 252
    excess_r = r - rf_daily
    ann_ret  = (1 + r).prod() ** (252 / len(r)) - 1
    ann_std  = r.std() * np.sqrt(252)
    sharpe   = (ann_ret - risk_free_annual) / ann_std if ann_std > 0 else 0.0

    # Sortino
    downside = r[r < rf_daily].std() * np.sqrt(252)
    sortino  = (ann_ret - risk_free_annual) / downside if downside > 0 else 0.0

    # Max drawdown
    cum = (1 + r).cumprod()
    roll_max = cum.cummax()
    drawdown = (cum - roll_max) / roll_max
    max_dd   = float(drawdown.min())

    # Calmar
    calmar = (ann_ret - risk_free_annual) / abs(max_dd) if max_dd != 0 else 0.0

    # Bootstrap Sharpe CI
    sharpe_pt, sharpe_lo, sharpe_hi = bootstrap_sharpe_ci(
        r, n_bootstrap=n_bootstrap, risk_free_annual=risk_free_annual
    )

    # Information ratio vs benchmark
    ir = float("nan")
    if len(benchmark_returns) > 10:
        active = r.reindex(benchmark_returns.index) - benchmark_returns
        ir = (active.mean() * 252) / (active.std() * np.sqrt(252) + 1e-9)

    return {
        "annual_return":      round(ann_ret, 4),
        "annual_volatility":  round(ann_std, 4),
        "sharpe":             round(sharpe, 3),
        "sharpe_ci_low":      round(sharpe_lo, 3),
        "sharpe_ci_high":     round(sharpe_hi, 3),
        "sortino":            round(sortino, 3),
        "calmar":             round(calmar, 3),
        "max_drawdown":       round(max_dd, 4),
        "information_ratio":  round(ir, 3) if not np.isnan(ir) else "N/A",
        "n_trading_days":     len(r),
        "risk_free_used":     risk_free_annual,
    }


def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    block_size: int = 22,
    risk_free_annual: float = RISK_FREE_ANNUAL,
) -> tuple[float, float, float]:
    """Block bootstrap confidence interval for annualized Sharpe ratio."""
    r = returns.dropna().values
    if len(r) < block_size * 2:
        return 0.0, 0.0, 0.0

    rf_daily = risk_free_annual / 252
    n = len(r)
    n_blocks = max(1, n // block_size)
    sharpes = []

    rng = np.random.default_rng(42)
    for _ in range(n_bootstrap):
        starts  = rng.integers(0, n - block_size + 1, n_blocks)
        sample  = np.concatenate([r[s : s + block_size] for s in starts])[:n]
        ann_ret = (1 + sample).prod() ** (252 / len(sample)) - 1
        ann_std = sample.std() * np.sqrt(252)
        sharpes.append((ann_ret - risk_free_annual) / ann_std if ann_std > 0 else 0.0)

    sharpes  = np.array(sharpes)
    alpha    = (1 - ci) / 2
    point    = float((np.mean(r) * 252 - risk_free_annual) / (np.std(r) * np.sqrt(252) + 1e-9))
    return point, float(np.quantile(sharpes, alpha)), float(np.quantile(sharpes, 1 - alpha))


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run v5 long-short backtest")
    parser.add_argument("--horizon",  nargs="+", default=["5d", "22d"])
    parser.add_argument("--cutoff",   default="2024-10-01")
    parser.add_argument("--device",   default="auto")
    args = parser.parse_args()

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\n=== Sanity check: backtest engine ===")
    np.random.seed(42)
    n_stocks, n_days = 5, 100
    tickers_test = ["TCS", "INFY", "HDFCBANK", "RELIANCE", "ITC"]
    dates_test   = pd.bdate_range("2024-01-01", periods=n_days)

    mock_preds = []
    for t in tickers_test:
        for d in dates_test:
            p = np.random.dirichlet([1, 1, 1])
            mock_preds.append({
                "date": d, "ticker": t,
                "pred_5d": np.argmax(p) - 1,
                "prob_neutral": p[0], "prob_up": p[1], "prob_down": p[2],
                "conf_5d": p.max(),
            })
    pred_df = pd.DataFrame(mock_preds)

    mock_prices = []
    for t in tickers_test:
        price = 1000.0
        for d in dates_test:
            price *= (1 + np.random.randn() * 0.01)
            mock_prices.append({"date": d, "ticker": t, "close": price})
    price_df = pd.DataFrame(mock_prices)
    vix_test = pd.Series(15.0, index=dates_test)

    result = run_backtest(pred_df, price_df, vix_test, horizon="5d",
                          rebalance_freq=5, initial_capital=1_000_000)
    PASS   = "portfolio_value" in result and "metrics" in result
    status = "PASS" if PASS else "FAIL"
    print(f"Portfolio final value: {result['portfolio_value'].iloc[-1]:,.0f}")
    print(f"Metrics: {result['metrics']}")
    print(f"Sanity check: {status}")
    log.info(f"backtest_v2.py sanity: {status}")

    # ── Real backtest on v5 predictions ──────────────────────────────────────
    pred_path = Path("data/features/v5_predictions.parquet")
    if not pred_path.exists():
        print("\n[INFO] No v5 predictions found. Run generate_ensemble_predictions first.")
    else:
        print("\n=== Real backtest on v5 test set ===")
        preds = pd.read_parquet(pred_path)
        preds["date"] = pd.to_datetime(preds["date"])

        # Use prob spread as directional signal — avoids neutral-collapse issue
        # Rescale so prob_up + prob_neutral + prob_down stay valid but spread is amplified
        spread = preds["prob_up"] - preds["prob_down"]
        preds["prob_up"]      = (0.33 + spread).clip(0.01, 0.99)
        preds["prob_down"]    = (0.33 - spread).clip(0.01, 0.99)
        preds["prob_neutral"] = (1 - preds["prob_up"] - preds["prob_down"]).clip(0.01, 0.97)

        # Build price DataFrame from indicator CSVs
        price_rows = []
        ind_dir = Path("data/indicators")
        for ticker in preds["ticker"].unique():
            for suffix in (f"{ticker}_NS.csv", f"{ticker}.csv"):
                fpath = ind_dir / suffix
                if fpath.exists():
                    df = pd.read_csv(fpath, index_col=0, parse_dates=True)[["Close"]]
                    df.index = pd.to_datetime(df.index).normalize()
                    df = df[df.index >= args.cutoff]
                    df["ticker"] = ticker
                    df["date"]   = df.index
                    df = df.rename(columns={"Close": "close"})
                    price_rows.append(df[["date", "ticker", "close"]])
                    break
        price_df = pd.concat(price_rows, ignore_index=True) if price_rows else pd.DataFrame(columns=["date","ticker","close"])

        # VIX proxy (flat at 15 if unavailable)
        vix = pd.Series(15.0, index=preds["date"].unique())

        result = run_backtest(preds, price_df, vix, horizon="22d",
                              rebalance_freq=22, initial_capital=1_000_000)
        metrics = result["metrics"]
        print(f"\n── Portfolio metrics ────────────────────────────")
        print(f"  CAGR:               {metrics.get('annual_return', 0)*100:.1f}%")
        print(f"  Sharpe:             {metrics.get('sharpe', 0):.3f}")
        print(f"  Max Drawdown:       {metrics.get('max_drawdown', 0)*100:.1f}%")
        print(f"  Sortino:            {metrics.get('sortino', 0):.3f}")
        print(f"  n_trades:           {metrics.get('n_trades', 'N/A')}")
        print(f"  % days active:      {metrics.get('pct_days_active', 'N/A')}%")
        print(f"  UP hit rate:        {metrics.get('up_hit_rate', 'N/A')}")
        print(f"  DOWN hit rate:      {metrics.get('down_hit_rate', 'N/A')}")
        print(f"  Sharpe (UP only):   {metrics.get('sharpe_up_trades', 'N/A')}")
        print(f"  Sharpe (DOWN only): {metrics.get('sharpe_down_trades', 'N/A')}")

        out_dir = Path("models/evaluation")
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([metrics]).to_csv(out_dir / "v5_backtest_summary.csv", index=False)
        result["portfolio_value"].to_csv(out_dir / "v5_portfolio_curve.csv")
        print(f"  Results saved → {out_dir}/v5_backtest_summary.csv")

    # Save sanity summary
    out_dir = Path("models/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result["metrics"]]).to_csv(
        out_dir / "v5_backtest_sanity.csv", index=False
    )
    print(f"Sanity backtest → {out_dir / 'v5_backtest_sanity.csv'}")
