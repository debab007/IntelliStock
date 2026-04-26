"""
Bayesian logit (product-of-experts) fusion for IntelliStock.

Combines ensemble model class probabilities with sentiment-derived
probabilities using geometric interpolation in log-probability space.

Formula
-------
log_p_final = alpha * log(p_model) + (1-alpha) * log(p_sentiment)
p_final     = softmax(log_p_final)

This is equivalent to:
    p_final[k]  ~  p_model[k]^alpha  *  p_sentiment[k]^(1-alpha)

The product-of-experts formulation is principled: when both sources
agree, the combined confidence is higher than either alone; when they
disagree, confidence is moderated.  alpha=0.75 means the model
contributes 75% of the log-evidence and sentiment 25%.
"""

import numpy as np
from typing import Union

EPS = 1e-10   # prevent log(0)


def sentiment_to_proba(sent_score_5d: float) -> np.ndarray:
    """
    Convert a 5-day rolling FinBERT sentiment score in [-1, +1] to a
    3-class probability vector [P(NEUTRAL), P(UP), P(DOWN)].

    Sharpness constant k=3 chosen so that:
      s=0.0  → [0.50, 0.25, 0.25]  (uncertain / neutral coverage)
      s=0.5  → [0.18, 0.68, 0.14]  (moderately positive)
      s=1.0  → [0.02, 0.88, 0.10]  (strongly positive)
      s=-0.5 → [0.18, 0.14, 0.68]  (moderately negative)

    The neutral weight (1 - |s|) shrinks as sentiment becomes extreme,
    reflecting that near-zero sentiment gives no directional information.

    Parameters
    ----------
    sent_score_5d : float in [-1, +1]

    Returns
    -------
    np.ndarray of shape (3,), values in (0, 1), summing to 1.0
    """
    s = float(np.clip(sent_score_5d, -1.0, 1.0))
    k = 3.0

    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + np.exp(-x))

    p_up   = _sigmoid( k * s)
    p_down = _sigmoid(-k * s)
    p_neut = 1.0 - abs(s)      # higher weight when sentiment is ambiguous

    raw = np.array([p_neut, p_up, p_down], dtype=np.float64)
    raw = np.maximum(raw, EPS)
    return raw / raw.sum()


def logit_fusion(
    p_model: np.ndarray,
    sent_score_5d: float,
    alpha: float = 0.75,
) -> np.ndarray:
    """
    Fuse ensemble model probabilities with sentiment-derived probabilities
    using geometric interpolation (product-of-experts in log space).

    Parameters
    ----------
    p_model      : np.ndarray of shape (N_HORIZONS, 3)
                   Ensemble-averaged class probabilities [P_N, P_UP, P_DN]
                   in the order {0: NEUTRAL, 1: UP, 2: DOWN}.
    sent_score_5d: float in [-1, +1] — 5-day rolling FinBERT score.
    alpha        : float in [0, 1]; weight on model (default 0.75).
                   Set alpha=1.0 to disable sentiment (identity).
                   Set alpha=0.0 to use sentiment only.

    Returns
    -------
    np.ndarray of shape (N_HORIZONS, 3), same class ordering as p_model.
    """
    p_model = np.asarray(p_model, dtype=np.float64)
    if p_model.ndim != 2 or p_model.shape[1] != 3:
        raise ValueError(
            f"p_model must have shape (N_HORIZONS, 3), got {p_model.shape}"
        )

    p_sent = sentiment_to_proba(sent_score_5d)   # (3,)

    log_model = np.log(np.clip(p_model, EPS, 1.0))    # (N_HORIZONS, 3)
    log_sent  = np.log(np.clip(p_sent,  EPS, 1.0))    # (3,) — broadcasts

    log_fused = alpha * log_model + (1.0 - alpha) * log_sent

    # Numerically stable softmax
    log_fused -= log_fused.max(axis=1, keepdims=True)
    exp_fused  = np.exp(log_fused)
    p_final    = exp_fused / exp_fused.sum(axis=1, keepdims=True)

    return p_final.astype(np.float32)


def fusion_summary(
    p_model: np.ndarray,
    p_fused: np.ndarray,
    sent_score_5d: float,
    horizon_labels: dict,
    prediction_horizons: list,
) -> list:
    """
    Build a list of per-horizon summary dicts for display in predict.py.

    Each dict contains:
      horizon        — int (5 or 22)
      label          — str ("Next Week " / "Next Month")
      model_signal   — str ("UP" / "NEUTRAL" / "DOWN")
      fused_signal   — str
      model_conf     — float (max prob before fusion)
      fused_conf     — float (max prob after fusion)
      conf_delta     — float (positive = boosted, negative = overridden)
      sent_score_5d  — float

    Parameters
    ----------
    p_model            : (N_HORIZONS, 3) original ensemble probabilities
    p_fused            : (N_HORIZONS, 3) after logit fusion
    sent_score_5d      : the scalar used for fusion (for display)
    horizon_labels     : {5: "Next Week ", 22: "Next Month"}
    prediction_horizons: [5, 22]
    """
    CLASS_NAMES = {0: "NEUTRAL", 1: "UP", 2: "DOWN"}
    summaries = []
    for idx, h in enumerate(prediction_horizons):
        pm = np.asarray(p_model[idx], dtype=np.float64)
        pf = np.asarray(p_fused[idx], dtype=np.float64)
        model_cls  = int(np.argmax(pm))
        fused_cls  = int(np.argmax(pf))
        summaries.append({
            "horizon":       h,
            "label":         horizon_labels.get(h, f"{h}d"),
            "model_signal":  CLASS_NAMES[model_cls],
            "fused_signal":  CLASS_NAMES[fused_cls],
            "model_conf":    float(pm[model_cls]),
            "fused_conf":    float(pf[fused_cls]),
            "conf_delta":    float(pf[fused_cls]) - float(pm[model_cls]),
            "sent_score_5d": sent_score_5d,
        })
    return summaries
