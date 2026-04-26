"""
Shared plotting utilities for IntelliStock.

All scripts import from here so chart styling is consistent and the
plotting code does not clutter the pipeline scripts.  Every function
saves to a file and closes the figure — no blocking plt.show() calls.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Training curves ───────────────────────────────────────────────────────────

def plot_training_curves(history, save_path: str,
                         baseline_acc: float = None) -> None:
    """Save loss and primary metric curves from a Keras training History."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    ax1.plot(history.history["loss"],     label="Train", linewidth=1.5)
    ax1.plot(history.history["val_loss"], label="Val",   linewidth=1.5)
    loss_name = "Huber Loss" if "mae" in history.history else "Binary Cross-Entropy Loss"
    ax1.set_title(loss_name)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    if "mae" in history.history:
        ax2.plot(history.history["mae"],     label="Train MAE", linewidth=1.5)
        ax2.plot(history.history["val_mae"], label="Val MAE",   linewidth=1.5)
        ax2.set_title("Mean Absolute Error (log-return scale)")
        ax2.set_ylabel("MAE")
    else:
        ax2.plot(history.history["accuracy"],     label="Train", linewidth=1.5)
        ax2.plot(history.history["val_accuracy"], label="Val",   linewidth=1.5)
        if baseline_acc is not None:
            ax2.axhline(baseline_acc, color="red", linestyle="--",
                        label=f"Naive baseline ({baseline_acc:.0%})", linewidth=1)
        ax2.set_title("Direction Accuracy")
        ax2.set_ylabel("Accuracy")

    ax2.set_xlabel("Epoch")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=120)
    plt.close()


# ── Multi-horizon prediction chart ───────────────────────────────────────────

def plot_prediction_chart(
    close_series,
    pred_prices: list,
    lower_bands: list,
    upper_bands: list,
    future_dates: list,
    horizon_labels: list,
    ticker: str,
    mc_samples: int,
    save_path: str,
    exp_rets: list = None,
    sigmas: list = None,
) -> None:
    """
    Professional forecast chart with High / Median / Low labels and % change.

    Each horizon gets a curved log-normal cone (green = upside, red = downside)
    with three explicit boundary lines and right-side annotations showing the
    price target and percentage change at each scenario endpoint.
    """
    import pandas as pd

    MEDIAN_COLORS = ["#2ecc71", "#e67e22"]   # 5-day=green, 22-day=orange
    last_date     = close_series.index[-1]
    last_close    = float(close_series.iloc[-1])
    last_fdate    = max(future_dates)
    total_span    = max((last_fdate - last_date).days, 1)

    fig, ax = plt.subplots(figsize=(15, 6))

    # Historical price line
    ax.plot(close_series.index, close_series.values,
            color="steelblue", linewidth=2, zorder=3)

    # Vertical "Today" separator
    ax.axvline(last_date, color="gray", linestyle=":", linewidth=1.2,
               alpha=0.55, zorder=2)

    # Extend x-axis to make room for right-side text labels
    extra = pd.Timedelta(days=int(total_span * 0.38))
    ax.set_xlim(close_series.index[0], last_fdate + extra)

    for i, (fdate, pred, lo, hi, label) in enumerate(
        zip(future_dates, pred_prices, lower_bands, upper_bands, horizon_labels)
    ):
        med_color = MEDIAN_COLORS[i % len(MEDIAN_COLORS)]
        total_cal = max((fdate - last_date).days, 1)

        if exp_rets is not None and sigmas is not None:
            exp_ret = exp_rets[i]
            sigma   = sigmas[i]
            t_frac  = np.linspace(0, 1.0, 300)
            dates_c = [last_date + pd.Timedelta(days=float(total_cal * f)) for f in t_frac]
            mid_c   = last_close * np.exp(exp_ret * t_frac)
            up_c    = last_close * np.exp(exp_ret * t_frac + 1.96 * sigma * np.sqrt(t_frac))
            dn_c    = last_close * np.exp(exp_ret * t_frac - 1.96 * sigma * np.sqrt(t_frac))

            ax.fill_between(dates_c, mid_c, up_c, alpha=0.17, color="#2ecc71", zorder=2)
            ax.fill_between(dates_c, dn_c,  mid_c, alpha=0.17, color="#e74c3c", zorder=2)
            ax.plot(dates_c, up_c,  "--", color="#27ae60", linewidth=0.9, alpha=0.7, zorder=3)
            ax.plot(dates_c, mid_c, "--", color=med_color, linewidth=1.5, alpha=0.85, zorder=3)
            ax.plot(dates_c, dn_c,  "--", color="#c0392b", linewidth=0.9, alpha=0.7, zorder=3)
        else:
            ax.plot([last_date, fdate], [last_close, pred], "--", color=med_color,
                    alpha=0.7, linewidth=1.4)
            ax.fill_between([last_date, fdate], [last_close, lo], [last_close, hi],
                            alpha=0.13, color=med_color)

        # Endpoint dots
        ax.scatter(fdate, hi,   color="#27ae60", zorder=5, s=55, marker="^")
        ax.scatter(fdate, pred, color=med_color, zorder=5, s=80, marker="o")
        ax.scatter(fdate, lo,   color="#c0392b", zorder=5, s=55, marker="v")

        # Right-side High / Median / Low annotations
        pct_hi  = (hi   / last_close - 1) * 100
        pct_med = (pred / last_close - 1) * 100
        pct_lo  = (lo   / last_close - 1) * 100
        x_ann   = fdate + pd.Timedelta(days=max(3, int(total_span * 0.04)))
        hor_name = label.split("(")[0].strip()

        ax.annotate(
            f"High  {pct_hi:+.1f}%\n₹{hi:,.0f}",
            xy=(fdate, hi), xytext=(x_ann, hi),
            fontsize=8.5, color="#27ae60", fontweight="bold", va="center",
            arrowprops=dict(arrowstyle="-", color="#27ae60", lw=0.7),
        )
        ax.annotate(
            f"Median  {pct_med:+.1f}%\n₹{pred:,.0f}  [{hor_name}]",
            xy=(fdate, pred), xytext=(x_ann, pred),
            fontsize=8.5, color="#555555", va="center",
            arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.7),
        )
        ax.annotate(
            f"Low  {pct_lo:+.1f}%\n₹{lo:,.0f}",
            xy=(fdate, lo), xytext=(x_ann, lo),
            fontsize=8.5, color="#c0392b", fontweight="bold", va="center",
            arrowprops=dict(arrowstyle="-", color="#c0392b", lw=0.7),
        )

    # Minimal legend
    ax.plot([], [], color="steelblue",  linewidth=2,   label="Historical Close")
    ax.plot([], [], "--", color="#27ae60", linewidth=1, label="High (95th pct)")
    ax.plot([], [], "--", color="#c0392b", linewidth=1, label="Low (5th pct)")
    ax.legend(loc="upper left", fontsize=8)

    ax.set_title(f"{ticker}  —  Price Forecast  ({mc_samples} MC samples)", fontsize=12)
    ax.set_xlabel("Date"); ax.set_ylabel("Close Price (INR)")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate(rotation=45)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close()


# ── Confusion matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(cm: np.ndarray, class_names: list,
                          title: str = "Confusion Matrix",
                          save_path: str = None) -> None:
    """Heatmap confusion matrix for 3-class (NEUTRAL/UP/DOWN) classification."""
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(n)); ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title)

    total = cm.sum()
    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j]/total:.1%})",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=9)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=120)
    plt.close()


# ── Confidence distribution ───────────────────────────────────────────────────

def plot_confidence_distribution(y_prob: np.ndarray, save_path: str) -> None:
    """Histogram of predicted P(UP) values across the validation set."""
    plt.figure(figsize=(8, 4))
    plt.hist(y_prob, bins=50, color="steelblue", edgecolor="white", alpha=0.85)
    plt.axvline(0.5, color="red", linestyle="--", label="Decision boundary (0.5)")
    plt.title("Distribution of Predicted P(UP) — Validation Set")
    plt.xlabel("P(UP)"); plt.ylabel("Count")
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=120)
    plt.close()


# ── Sharpe ratio ─────────────────────────────────────────────────────────────

def compute_sharpe_ratio(y_true_returns: np.ndarray, signals: np.ndarray,
                         rf_daily: float = 0.06 / 252,
                         periods_per_year: int = 252,
                         cost_per_trade: float = 0.0) -> float:
    """
    Annualized Sharpe ratio for a long-flat strategy with optional round-trip costs.

    signals       : 1.0 = invest, 0.0 = hold cash
    rf_daily      : daily risk-free rate (default: 6% Indian T-bill / 252)
    cost_per_trade: round-trip transaction cost deducted on each signal change
                    (default 0.0 for backward compatibility; pass 0.0020 for
                    realistic NSE estimate: ~10 bps brokerage + STT each side)
    """
    trades        = np.abs(np.diff(signals, prepend=0.0))   # 1 where signal flips
    strat_returns = signals * y_true_returns - trades * cost_per_trade
    excess        = strat_returns - rf_daily
    std           = np.std(strat_returns, ddof=1)
    if std < 1e-10:
        return 0.0
    return float((np.mean(excess) / std) * np.sqrt(periods_per_year))


# ── Predicted vs Actual price (time-series) ──────────────────────────────────

def plot_predicted_vs_actual_price(
    dates,
    actual_prices: np.ndarray,
    pred_prices: np.ndarray,
    ticker_name: str,
    save_path: str,
) -> None:
    """
    Two-panel chart for a single stock's validation period:
      Top    — actual close vs 1-day-ahead predicted close price
      Bottom — prediction error (predicted − actual) as a signed bar area
    """
    actual = np.asarray(actual_prices)
    pred   = np.asarray(pred_prices)
    error  = pred - actual
    x      = np.arange(len(dates))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    ax1.plot(x, actual, label="Actual Close",           color="steelblue", linewidth=1.5)
    ax1.plot(x, pred,   label="Predicted (1-day ahead)",color="orange",    linewidth=1.2,
             linestyle="--", alpha=0.85)
    ax1.set_title(f"{ticker_name}  —  Predicted vs Actual Close Price  (Validation Set, 1-day horizon)")
    ax1.set_ylabel("Price (INR)")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.fill_between(x, error, 0, where=(error >= 0),
                     color="#2ecc71", alpha=0.55, label="Over-prediction")
    ax2.fill_between(x, error, 0, where=(error < 0),
                     color="#e74c3c", alpha=0.55, label="Under-prediction")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Error (₹)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    # Show a subset of date labels on the x-axis
    step   = max(1, len(dates) // 10)
    ticks  = x[::step]
    labels = [str(dates[i])[:10] for i in ticks]
    ax2.set_xticks(ticks)
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax2.set_xlabel("Date")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=120)
    plt.close()


# ── Simulated portfolio ───────────────────────────────────────────────────────

def plot_simulated_portfolio(y_true_returns: np.ndarray, y_prob: np.ndarray,
                             save_path: str, start_capital: float = 10_000,
                             cost_per_trade: float = 0.0) -> None:
    """
    Simulate two strategies over the validation set:
      Model strategy : invest when signal > 0.5, hold cash otherwise.
      Buy-and-hold   : always invested.
    y_true_returns must be raw log returns (not binary labels).
    y_prob can be probabilities or 0/1 signals.
    cost_per_trade : round-trip transaction cost applied on each signal change.
    """
    model_signal  = (y_prob > 0.5).astype(float)
    trades        = np.abs(np.diff(model_signal, prepend=0.0))
    model_returns = model_signal * y_true_returns - trades * cost_per_trade
    bah_returns   = y_true_returns

    model_equity = start_capital * np.exp(np.cumsum(model_returns))
    bah_equity   = start_capital * np.exp(np.cumsum(bah_returns))

    plt.figure(figsize=(12, 5))
    plt.plot(model_equity, label="Model strategy", color="steelblue", linewidth=1.5)
    plt.plot(bah_equity,   label="Buy-and-hold",   color="orange",    linewidth=1.5, linestyle="--")
    plt.axhline(start_capital, color="grey", linestyle=":", linewidth=1)
    plt.title(f"Simulated Portfolio — ₹{start_capital:,.0f} Starting Capital  (1-Day Horizon)")
    plt.xlabel("Validation sequence index"); plt.ylabel("Portfolio value (₹)")
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=120)
    plt.close()
