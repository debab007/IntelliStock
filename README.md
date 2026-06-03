# IntelliStock v5 — Multi-Horizon NSE Stock Direction Prediction
*B.Tech Final Year Project — Debasish Bhuyan*

> **v5 upgrade**: Triple-barrier labels · Temporal Fusion Transformer · Cross-modal sentiment fusion ·
> MuRIL Hindi NLP · Sector graph attention · Meta-labeling · EnbPI conformal prediction ·
> Long-short portfolio with half-Kelly sizing.

A machine learning pipeline that predicts the **5-day and 22-day direction** (UP / NEUTRAL / DOWN) of 90 Indian NSE-listed stocks using an ensemble of Temporal Fusion Transformers trained on 73 features across 10 years of data.

---

## Architecture (v5)

```
┌─────────────────────────────────────────────────────────────────────┐
│                     IntelliStock v5 Pipeline                        │
├─────────────────────────────────────────────────────────────────────┤
│  DATA SOURCES (free, open)                                          │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ │
│  │ yfinance │ │  Kaggle  │ │  GDELT   │ │   BSE    │ │  NSE F&O │ │
│  │  OHLCV   │ │  News    │ │  Tone    │ │ Announce │ │ Bhavcopy │ │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ │
│       │       Feature Engineering (73 features)             │       │
│       │  46 v4 tech + 8 sentiment + 8 BSE + 6 FII/DII + 5 Opt     │
│  ┌────▼─────────────────────────────────────────────────────▼────┐  │
│  │         IntelliStockTFT — Temporal Fusion Transformer         │  │
│  │  Price LSTM ←── Cross-Attention ──► Sentiment BiLSTM          │  │
│  │  + GATConv Sector Graph (90 stocks, dynamic correlations)     │  │
│  │  Dual Heads: Regression + 3-class Classification per horizon  │  │
│  └────────────────────────┬───────────────────────────────────────┘  │
│                           │ 5-seed ensemble                          │
│  ┌────────────────────────▼───────────────────────────────────────┐  │
│  │  EnbPI Conformal Filter + LightGBM Meta-Labeler                │  │
│  │  Half-Kelly Sizing · VIX Regime · Sector Cap · Long-Short      │  │
│  └────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

## Results

| Metric | v4 Baseline | v5 Target |
|--------|-------------|-----------|
| 5d accuracy | 33.34% | 40–44% |
| 22d accuracy | 35.35% | 42–46% |
| PT test p-value (22d) | ~0.04 | < 0.001 |
| IC (22d, Spearman) | ~0.02 | 0.05–0.07 |
| Sharpe (long-only) | 0.54 | 0.8–1.0 |
| Sharpe (long-short) | N/A | 1.0–1.3 |
| Max drawdown | ~35% | < 15% |

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements_v2.txt

# 2. Download Kaggle Indian Financial News manually:
#    https://www.kaggle.com/datasets/hkapoor/indian-financial-news-articles-20032020
#    Place at: data/news/kaggle_indian_news.csv

# 3. Run full pipeline
bash run_all.sh

# 4. Predict (v5)
python scripts/predict.py --ticker RELIANCE.NS --version v5

# 5. Predict (v4 — unchanged)
python scripts/predict.py --ticker RELIANCE.NS --version v4
```

---

## Disclaimers

> ⚠️ **Academic project only.** NOT investment advice. Not for real capital management.

> ⚠️ **Survivorship bias:** Universe = 90 stocks surviving to 2024. See Ranse et al. (arXiv:2603.19380).

> ⚠️ **Risk-free rate:** Sharpe uses India 10Y G-Sec (~7%), not 0%.

---

## References

1. López de Prado (2018). *Advances in Financial Machine Learning*. Wiley.
2. Lim et al. (2021). Temporal Fusion Transformers. *IJF*, 37(4).
3. Xu & Xie (2021). EnbPI Conformal Prediction. *ICML*.
4. Pesaran & Timmermann (1992). PT directional test. *JBES*.
5. Pei et al. (2025). Cross-Modal Temporal Fusion. arXiv:2504.13522.
6. Ranse et al. (2025). Survivorship Bias on NSE. arXiv:2603.19380.

---

*v4 original README below (preserved for compatibility)*

---

# IntelliStock — NSE Stock Direction Prediction with LSTM

A machine learning pipeline that predicts the **next-day direction** (UP / DOWN) of Indian NSE-listed stocks using a universal LSTM classifier trained on 90 stocks across 11 years of data.

---

## Motivation

Short-term stock price prediction is one of the most studied problems in quantitative finance. This project explores whether a **single universal LSTM model** — trained across 90 NSE stocks from multiple sectors — can learn generalised market patterns and outperform a naive directional baseline. Monte Carlo Dropout is used to quantify prediction uncertainty, making each forecast actionable with a confidence score.

---

## Key Features

| Feature | Detail |
|---------|--------|
| **90 NSE stocks** | IT, Banking, FMCG, Energy, Auto, Metals, Pharma, Telecom, Infra |
| **20 input features** | OHLCV + 13 technical indicators + 2 Nifty market-context features |
| **60-day lookback** | Each prediction uses 60 trading days (~3 months) of history |
| **Universal model** | One model trained on all stocks — scale-agnostic via global MinMaxScaler |
| **Temporal split** | Train/val split done *per stock* at 80% time boundary (no future leakage) |
| **MC Dropout** | 100 stochastic forward passes give a confidence interval on every prediction |
| **Live prediction** | Fetches real-time data via yfinance with 24-hour local cache |

---

## Model Architecture

```
Input: (batch, 60 days, 20 features)
        │
   LSTM(64 units)          ← learns temporal dependencies in price/indicator sequence
        │
   Dropout(0.3)            ← kept active at inference for Monte Carlo uncertainty
        │
   Dense(32, ReLU)         ← non-linear projection
        │
   Dropout(0.2)
        │
   Dense(1, Sigmoid)       ← outputs P(next day is UP) in [0, 1]

Loss     : Binary Cross-Entropy
Optimizer: Adam (lr = 1e-3, reduced on plateau)
```

---

## Dataset

- **Source**: Yahoo Finance via `yfinance`
- **Date range**: 1 January 2015 – present
- **Stocks**: 90 NSE-listed companies (see `scripts/collect_data.py` for the full list)
- **Market index**: Nifty 50 (`^NSEI`) merged as a market-wide context feature
- **Training sequences**: ~150,000 (80% per-stock, time-ordered)
- **Validation sequences**: ~40,000 (last 20% of each stock's history)

### Input Features (20 total)

| Category | Features |
|----------|---------|
| Price (OHLCV) | Open, High, Low, Close, Volume |
| Moving averages | MA\_10, MA\_20, EMA\_10, EMA\_20 |
| Momentum | RSI, MACD, MACD\_signal, MACD\_diff |
| Volatility | BB\_high, BB\_low, BB\_mid, Returns, Volatility |
| Market context | Nifty\_Return, Nifty\_Volatility |

---

## Results

| Metric | Value |
|--------|-------|
| Validation direction accuracy | ~50–52% |
| Naive baseline (always predict majority) | ~50% |
| Model confidence (MC Dropout std) | ~1–3% |

> **Note**: Daily stock direction is inherently close to random (Efficient Market Hypothesis). Consistent accuracy above 52% is considered strong in quantitative finance and requires richer signals such as news sentiment, options flow, or earnings data.

---

## Project Structure

```
IntelliStock/
├── data/
│   ├── raw/            # Downloaded OHLCV CSVs (91 files)
│   ├── indicators/     # OHLCV + 20 engineered features (90 files)
│   ├── processed/      # NumPy arrays for training
│   └── cache/          # 24-hour prediction cache (auto-managed)
│
├── models/
│   ├── universal_lstm.keras   # Trained LSTM model
│   ├── training_loss.png      # Loss and accuracy curves
│   ├── evaluation/            # Output of scripts/evaluate.py
│   └── prediction_*.png       # Per-ticker prediction charts
│
├── scripts/
│   ├── collect_data.py        # Step 1 — download 90 stocks + Nifty 50
│   ├── generate_indicators.py # Step 2 — compute technical indicators
│   ├── preprocess_data.py     # Step 3 — scale, create sequences, split
│   ├── train_model.py         # Step 4 — train LSTM classifier
│   ├── predict.py             # Step 5 — live prediction (CLI)
│   └── evaluate.py            # Step 6 — full evaluation report
│
├── utils/
│   ├── config.py              # Central feature list and constants
│   ├── indicators.py          # Technical indicator computation
│   ├── preprocessing.py       # Scaler, sequence builder, time-split
│   └── visualization.py       # Shared plotting functions
│
├── notebooks/                 # Exploratory Jupyter notebooks
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Running the Pipeline

Steps 1–4 are run **once** to prepare data and train the model.

```bash
# Step 1 — Download historical data (~5 min, requires internet)
python scripts/collect_data.py

# Step 2 — Engineer technical indicators (~1 min)
python scripts/generate_indicators.py

# Step 3 — Preprocess into training arrays (~2 min)
python scripts/preprocess_data.py

# Step 4 — Train the LSTM model (~10–15 min on CPU)
python scripts/train_model.py

# Step 5 — Predict next-day direction for any NSE stock
python scripts/predict.py --ticker RELIANCE.NS --samples 100

# Step 6 — Full evaluation: confusion matrix, portfolio sim, sector breakdown
python scripts/evaluate.py
```

### Example prediction output

```
========================================================
  Ticker              : RELIANCE.NS
  Last close          : Rs.1,362.10
  P(UP) - MC mean     : 0.515  +/-  0.012
  Direction signal    : UP  (confidence: 3.1%)
  Est. next-day close : Rs.1,362.52
  95% price band      : Rs.1,361.84  -  Rs.1,363.19
========================================================
Chart saved -> models/prediction_RELIANCE_NS.png
```

---

## Limitations

1. **Prediction quality**: Daily returns are near-random; OHLCV alone has limited predictive power.
2. **Universal model trade-off**: One model for 90 stocks learns average behaviour, not stock-specific patterns.
3. **CPU training**: A GPU would reduce training from ~15 min to ~2 min.
4. **Price estimate is approximate**: The model predicts direction, not magnitude. The rupee price estimate maps confidence linearly to +/-1%.

---

## Future Work

- Add news sentiment features (FinBERT)
- Train per-sector models
- Experiment with Transformer / Attention architectures
- Build a Streamlit web app for live predictions
- Incorporate options implied volatility

---

## Technologies

`Python 3.13` · `TensorFlow 2.20` · `scikit-learn` · `yfinance` · `pandas` · `ta` · `matplotlib` · `joblib`
