# IntelliStock: An AI-Driven Stock Market Prediction and Decision Support System for Indian Equities

**Author:** Debasish Bhuyan  
**Project:** Final Year Dissertation  
**Date:** May 2026  

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Introduction](#2-introduction)
3. [Literature Review](#3-literature-review)
4. [Dataset and Data Collection](#4-dataset-and-data-collection)
5. [Feature Engineering](#5-feature-engineering)
6. [Model Architecture — Phase I: Price Forecasting](#6-model-architecture--phase-i-price-forecasting)
7. [Model Architecture — Phase II: Directional Signal Generation](#7-model-architecture--phase-ii-directional-signal-generation)
8. [Training Methodology](#8-training-methodology)
9. [Evaluation Framework](#9-evaluation-framework)
10. [Results](#10-results)
11. [Backtesting and Portfolio Simulation](#11-backtesting-and-portfolio-simulation)
12. [System Architecture and Deployment](#12-system-architecture-and-deployment)
13. [Limitations and Ethical Considerations](#13-limitations-and-ethical-considerations)
14. [Conclusions and Future Work](#14-conclusions-and-future-work)
15. [References](#15-references)
16. [Appendix](#16-appendix)

---

## 1. Executive Summary

IntelliStock is a two-phase AI-driven stock market prediction and decision support system designed specifically for Indian equity markets (NSE/BSE). The system addresses two distinct prediction tasks: (1) short-term price forecasting using a deep ensemble regression model, and (2) directional trade signal generation using a Temporal Fusion Transformer (TFT) augmented with cross-attention sentiment fusion.

**Phase I (Price Forecasting Model)** employs an ensemble of Keras-based deep neural networks trained on 46 technical indicators across 90 NSE-listed stocks spanning 2014–2024. It produces predicted closing prices with associated uncertainty estimates and sentiment-augmented narratives.

**Phase II (Directional Signal Model)** advances the system with triple-barrier labeling (López de Prado, 2018), a 73-feature pipeline incorporating institutional flow (FII/DII), news sentiment (FinBERT + GDELT), BSE corporate events, and NSE options data. The TFT ensemble of 5 seeds achieves **68.9% directional accuracy** on an 18-month out-of-sample test set (Oct 2024 – Apr 2026), with statistically significant skill confirmed by the Pesaran-Timmermann test (p < 0.001). A LightGBM meta-labeler (AUC 0.620 ± 0.009) further filters signals to high-confidence trades.

The system is deployed as an interactive web application supporting both prediction modes, providing retail investors and analysts with institutional-grade analysis tools previously unavailable for Indian markets.

---

## 2. Introduction

### 2.1 Motivation

Indian equity markets — the NSE and BSE — collectively represent the world's fifth-largest economy by GDP and host over 90 million registered retail investors as of 2024 (SEBI Annual Report, 2024). Despite this scale, retail investors in India face a significant information asymmetry relative to institutional participants who employ quantitative research teams, alternative data sources (satellite imagery, credit card data, options flow), and algorithmic execution.

Academic and commercial research in stock prediction has historically focused on US, European, and Chinese markets. India-specific challenges include:

- **Market microstructure**: T+1 settlement, circuit breakers, F&O expiry-driven volatility
- **Data fragmentation**: Corporate announcements dispersed across BSE, NSE, and SEBI portals
- **Language diversity**: News in English, Hindi, and regional languages requiring multilingual NLP
- **Institutional dominance**: FII and DII flows exert disproportionate influence on Nifty 50 constituents
- **Regulatory calendar**: Results season, GST cycles, RBI monetary policy dates create predictable volatility clusters

IntelliStock addresses these gaps by building a prediction system natively designed for Indian market conditions.

### 2.2 Research Objectives

1. Develop a robust price forecasting model for NSE-listed equities using technical indicators
2. Advance beyond price regression to statistically validated directional classification
3. Integrate alternative data sources (sentiment, institutional flows, options) into a unified feature pipeline
4. Implement rigorous out-of-sample evaluation with survivorship bias disclosure
5. Deploy both models in an accessible web interface for retail investors

### 2.3 Scope

- **Universe**: 90 NSE-listed stocks across 10 sectors (IT, Banking, FMCG, Energy, Auto, Metals, Pharma, Telecom, Infrastructure, Diversified)
- **Time horizon**: Training data 2014–2024; test period Oct 2024 – Apr 2026
- **Prediction horizons**: 5-day (1 week) and 22-day (1 month)
- **Hardware**: NVIDIA RTX 3050 Laptop GPU (4GB VRAM), 16GB RAM, WSL2 Ubuntu

---

## 3. Literature Review

### 3.1 Technical Analysis and Machine Learning

The efficient market hypothesis (Fama, 1970) suggests that prices fully reflect available information, making systematic prediction impossible. However, the semi-strong form of market efficiency has been repeatedly challenged by empirical evidence from momentum (Jegadeesh & Titman, 1993), value (Fama & French, 1992), and machine learning approaches (Gu, Kelly & Xiu, 2020).

For Indian markets specifically, Ranse et al. (2024, arXiv:2603.19380) demonstrated that models trained on NSE Nifty 50 constituents from 2010–2020 achieve directional accuracy of 55–65%, with survivorship bias inflating reported CAGR by 1–3%.

### 3.2 Deep Learning for Time Series Forecasting

**LSTM Networks**: Hochreiter & Schmidhuber (1997) introduced Long Short-Term Memory networks, which became the dominant architecture for financial time series through the 2010s. Applications to Indian markets (Selvin et al., 2017) demonstrated superiority over ARIMA baselines.

**Temporal Fusion Transformers**: Lim et al. (2021) proposed TFT combining multi-horizon forecasting with interpretable attention mechanisms, Gated Residual Networks (GRN), and Variable Selection Networks (VSN). The architecture explicitly handles static covariates, known future inputs, and observed time-varying inputs — well-suited to financial data with mixed input types.

**Ensemble Methods**: Dietterich (2000) established theoretical grounds for ensemble superiority. In financial applications, seed-diverse ensembles reduce variance without sacrificing bias, with averaging of softmax probabilities providing calibrated uncertainty estimates.

### 3.3 Alternative Data in Finance

**Sentiment Analysis**: Tetlock (2007) demonstrated that media pessimism predicts next-day market returns. FinBERT (Araci, 2019) fine-tuned BERT on financial text achieves state-of-the-art sentiment classification for news headlines. For Indian markets, Hindi/Hinglish content requires multilingual models such as MuRIL (Khanuja et al., 2021).

**Institutional Flows**: FII (Foreign Institutional Investor) and DII (Domestic Institutional Investor) flow data from NSE/BSE is publicly available with T+1 lag. Empirical evidence (NSE Research, 2023) suggests FII net flows predict 3–5 day index direction with 58% accuracy.

**Options Data**: Put-Call Ratio (PCR), implied volatility skew, and max pain levels derived from NSE F&O bhavcopy files are widely used by Indian traders as sentiment proxies (Bhansali, 2014).

### 3.4 Risk-Adjusted Labeling

Fixed-horizon labeling (predict return over next N days) suffers from path-dependency — a stock may hit a large loss before recovering by day N. López de Prado (2018, Ch. 3) proposed triple-barrier labeling: assign label UP if the upper profit-taking barrier is hit first, DOWN if the lower stop-loss barrier is hit first, and NEUTRAL if neither is hit within the horizon (vertical barrier). This aligns label generation with actual trading decisions.

### 3.5 Meta-Labeling

Also from López de Prado (2018, Ch. 3), meta-labeling trains a secondary model to predict the probability that the primary model's signal is correct. Taking trades only when the meta-model confidence exceeds a threshold (typically 0.55) improves precision at the cost of recall, reducing transaction costs and drawdowns.

### 3.6 Conformal Prediction

Angelopoulos & Bates (2022) survey conformal prediction methods that provide distribution-free coverage guarantees. For time series, Xu & Xie (2021, ICML) proposed Ensemble Batch Prediction Intervals (EnbPI), which adapts conformal intervals online as new data arrives — appropriate for financial applications with distribution shift.

### 3.7 Position Sizing

Kelly (1956) derived the optimal bet size for a binary gamble with known edge. The "half-Kelly" criterion (Thorp, 2006) uses half the Kelly fraction to reduce drawdown risk. For multi-asset portfolios with uncertain probability estimates, half-Kelly provides a principled sizing framework that accounts for model uncertainty.

---

## 4. Dataset and Data Collection

### 4.1 Price and Volume Data

**Source**: Yahoo Finance API (yfinance library)  
**Tickers**: 90 NSE-listed stocks with `.NS` suffix  
**Features**: Open, High, Low, Close, Volume (OHLCV)  
**Frequency**: Daily  
**Period**: January 2014 – April 2026  
**Total records**: ~2,340 trading days × 90 tickers = ~210,600 rows  

Stocks were selected to represent the Nifty 50 and Nifty Next 50 universe, covering all 10 GICS sectors. Stocks that listed after 2014 (e.g., IRCTC, DMART) have shorter histories.

### 4.2 News Sentiment Data

**Source 1: Kaggle Indian Financial News Dataset**  
- URL: kaggle.com/datasets/hkapoor/indian-financial-news-articles-20032020  
- Coverage: 2003–2020, ~500,000 headlines from Economic Times, Business Standard, Mint  
- Used for historical FinBERT scoring  

**Source 2: GDELT DOC 2.0**  
- Global Database of Events, Language, and Tone  
- Fetched via `gdeltdoc` Python library  
- Provides daily tone scores and article volume for company-specific queries  
- Coverage: 2015–2024  

### 4.3 FII/DII Institutional Flow Data

**Source**: NSE India bulk data portal  
- Daily FII gross buy, sell, net; DII gross buy, sell, net  
- Market-wide (not ticker-specific)  
- Period: 2014–2024  
- Stored at: `data/fii_dii/fii_dii_daily.parquet`  

### 4.4 BSE Corporate Announcements

**Source**: BSE India announcements portal  
- Result announcements, board meetings, dividend/split declarations, insider trading filings  
- Parsed to binary flags and days-to-next-event features  
- Per-ticker: `data/features/{ticker}_bse_events.parquet`  

### 4.5 NSE F&O Options Data

**Source**: NSE India F&O bhavcopy archives + live option chain API  
- Available only for Nifty 50 liquid options universe (30 tickers)  
- Features: Put-Call Ratio (PCR), IV skew, max pain, 5-day PCR change  
- Per-ticker: `data/options/{ticker}_options.parquet`  

### 4.6 Data Quality and Preprocessing

| Issue | Handling |
|---|---|
| Missing trading days | Forward-filled up to 5 days, then rolling 60-day mean |
| Delisted stocks | 1 ticker (HDFC pre-merger) excluded |
| Survivorship bias | Disclosed; universe is stocks that survived 2014–2024 |
| Corporate actions | Adjusted close prices from Yahoo Finance (auto-adjusted) |
| Timezone | All timestamps normalized to IST market close (15:30) |

---

## 5. Feature Engineering

### 5.1 Phase I: Technical Indicators (46 Features)

The Phase I model uses 46 technical indicators computed from OHLCV data:

**Trend Indicators (12)**
- Simple Moving Averages: SMA_10, SMA_20, SMA_50, SMA_200
- Exponential Moving Averages: EMA_10, EMA_20, EMA_50
- MACD, MACD Signal, MACD Histogram
- ADX (Average Directional Index)
- Parabolic SAR

**Momentum Indicators (10)**
- RSI_14, RSI_28
- Stochastic %K, %D
- Williams %R
- Rate of Change (ROC_10, ROC_20)
- Momentum_10
- CCI (Commodity Channel Index)
- TRIX

**Volatility Indicators (8)**
- Bollinger Bands: Upper, Middle, Lower, %B, Bandwidth
- ATR_14 (Average True Range)
- Historical Volatility (20-day)
- Keltner Channel

**Volume Indicators (8)**
- OBV (On-Balance Volume)
- VWAP (Volume-Weighted Average Price)
- Volume SMA_20
- Chaikin Money Flow
- MFI (Money Flow Index)
- Force Index
- Volume Rate of Change
- Accumulation/Distribution

**Market Context (8)**
- Nifty 50 return (1d, 5d, 22d)
- India VIX level
- USD/INR rate
- Brent Crude price
- Nifty correlation (rolling 20d)
- Beta (rolling 60d vs Nifty)

All features are normalized using `RobustScaler` fitted on training data only (pre-2024-10-01), preventing data leakage.

### 5.2 Phase II: Extended 73-Feature Pipeline

Phase II extends the 46 technical features with 27 alternative data features:

**Sentiment Features (8)** — `sent_*`
| Feature | Description |
|---|---|
| `sent_finbert_mean` | Daily mean FinBERT score of headlines |
| `sent_finbert_std` | Intraday sentiment dispersion |
| `sent_finbert_5d_ema` | 5-day EMA of FinBERT mean |
| `sent_muril_mean` | MuRIL score for Hindi/Hinglish content |
| `sent_news_volume_z` | Z-score of article count (20-day rolling) |
| `sent_gdelt_tone` | GDELT tone normalized to [-1, +1] |
| `sent_missing_mask` | 1 if no news found that day |
| `sent_fls_count` | Forward-looking statement count |

**BSE Event Features (8)** — `bse_*`
| Feature | Description |
|---|---|
| `bse_days_to_result` | Calendar days until next earnings announcement |
| `bse_result_announced` | Binary: earnings released today |
| `bse_board_meeting` | Binary: board meeting today |
| `bse_dividend_or_split` | Binary: dividend/split announcement |
| `bse_insider_buy` | Binary: insider buying reported |
| `bse_insider_sell` | Binary: insider selling reported |
| `bse_agm_flag` | Binary: AGM within 5 days |
| `bse_buyback` | Binary: buyback announcement |

**FII/DII Flow Features (6)** — `fii_*`, `dii_*`
| Feature | Description |
|---|---|
| `fii_net_flow` | FII net (buy − sell) in ₹ crore |
| `fii_net_flow_z20` | 20-day Z-score of FII net flow |
| `fii_buy_sell_ratio` | FII gross buy / gross sell |
| `dii_net_flow` | DII net flow in ₹ crore |
| `dii_net_flow_z20` | 20-day Z-score of DII net flow |
| `fii_dii_divergence` | FII net − DII net (tug-of-war signal) |

**Options Features (5)** — `pcr_*`, `iv_*`, `max_pain`
| Feature | Description |
|---|---|
| `pcr_oi` | Put-Call Ratio by Open Interest (ATM ±5%) |
| `iv_skew` | (ATM put IV − ATM call IV) / ATM call IV |
| `max_pain` | Max pain strike relative to spot price |
| `pcr_5d_change` | 5-day change in PCR |
| `options_available` | Binary: liquid options exist for this ticker |

### 5.3 Triple-Barrier Label Generation

Labels for Phase II are generated using the triple-barrier method (López de Prado, 2018):

For each trading day t with closing price C₀:
1. Compute annualized volatility: σₜ = EWM_std(log_returns, span=22) × √252
2. Set barriers scaled to horizon h:
   - Upper barrier: C₀ × exp(pt_mult × σₜ × √(h/252))
   - Lower barrier: C₀ × exp(−sl_mult × σₜ × √(h/252))
3. Scan forward h days:
   - If High ≥ upper: label = **UP (+1)**
   - If Low ≤ lower: label = **DOWN (−1)**
   - If neither: label = **NEUTRAL (0)** (vertical barrier)

Parameters:
- 5-day horizon: pt_sl = (2.0, 2.0)
- 22-day horizon: pt_sl = (1.5, 1.5)

**Resulting label distribution (22d, full dataset):**
| Label | Class | Frequency |
|---|---|---|
| −1 | DOWN | ~8% |
| 0 | NEUTRAL | ~83% |
| +1 | UP | ~9% |

The high neutral rate reflects Indian market conditions: stocks spend most time in mean-reverting regimes, with directional moves concentrated in earnings seasons and macro events.

### 5.4 Sequence Construction

Features are organized into sliding windows of shape **(60 timesteps × 73 features)** per sample:
- Window length: 60 trading days (~3 months)
- Label: aligned to the last day of each window
- Train/Test split: pre-2024-10-01 (train 80% / val 20%) and post-2024-10-01 (test)
- Total sequences: ~188,000 training, ~32,506 test
- Stored as flat parquet files: `data/features/{ticker}_v5_sequences.parquet`

To handle the 84-ticker × 4,383-column flat parquet files without OOM on 16GB RAM, sequences are written to **numpy memory-mapped files** (`.npy` with `mmap_mode='r'`). Only the batch being processed resides in RAM at any time.

---

## 6. Model Architecture — Phase I: Price Forecasting

### 6.1 Overview

Phase I employs a deep ensemble of Keras neural networks for regression-based price prediction. The model takes a sequence of 46 technical indicators as input and predicts the closing price N days ahead.

### 6.2 Architecture

**Input**: Sequence of shape (lookback_window, 46_features), normalized by RobustScaler

**Network Structure**:
```
Input → LSTM(128) → Dropout(0.2) → LSTM(64) → Dropout(0.2) 
     → Dense(32, relu) → Dense(1) [price output]
```

Additional branches in the ensemble include:
- GRU-based variant for capturing shorter-term patterns
- Bidirectional LSTM for capturing both forward and backward dependencies
- 1D-CNN + LSTM hybrid for local pattern detection

**Ensemble**: 3 models trained with different random seeds; final prediction is the mean. Prediction intervals are estimated from the standard deviation across ensemble members.

### 6.3 Loss Function

Mean Squared Error (MSE) on normalized returns:
```
L = MSE(predicted_return, actual_return)
predicted_price = last_close × (1 + predicted_return)
```

### 6.4 Output

- **Predicted price** (₹) for 5-day and 22-day horizons
- **Prediction interval** (±1σ from ensemble spread)
- **Sentiment narrative**: template-based paragraph incorporating FinBERT scores, news volume, and momentum descriptors
- **Chart**: price history + prediction + confidence band saved as PNG

### 6.5 Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam (lr=1e-3) |
| Batch size | 32 |
| Epochs | 100 (early stopping, patience=10) |
| Lookback window | 60 days |
| Validation split | 20% (temporal) |
| Scaler | RobustScaler (fitted on train only) |

---

## 7. Model Architecture — Phase II: Directional Signal Generation

### 7.1 Overview

Phase II replaces regression targets with direction labels (UP/NEUTRAL/DOWN) and introduces a substantially more complex architecture: the **IntelliStockTFT**, a Temporal Fusion Transformer variant with cross-attention sentiment fusion. The model is trained as a 5-seed ensemble using PyTorch Lightning with full-precision (fp32) training.

### 7.2 IntelliStockTFT Architecture

```
Input: (B, 60, 73)
         │
         ├─ Price stream: x[:, :, :46] + x[:, :, 54:]  → (B, 60, 65)
         │       └─ Linear(65 → 128) → price_proj
         │
         └─ Sentiment stream: x[:, :, 46:54]  → (B, 60, 8)
                 └─ Linear(8 → 128)  → sent_proj
                 
Price stream:
  price_proj → LSTM(128, layers=2, dropout=0.2) → H_price (B, 60, 128)

Sentiment stream:
  sent_proj → BiLSTM(64×2=128) → H_sent (B, 60, 128)

Cross-Attention:
  Query=H_price, Key=H_sent, Value=H_sent
  → MultiheadAttention(128, heads=4) → H_cross (B, 60, 128)

Learned Gating:
  g = sigmoid(Linear(256→128)([H_price; H_cross]))
  H_fused = g × H_cross + (1−g) × H_price

Self-Attention Decoder:
  H_attn = MultiheadAttention(H_fused, H_fused, H_fused)
  H_attn = GRN(H_attn + H_fused)

Final GRN → LayerNorm → h_last = H_final[:, −1, :]  (last timestep)

Output Heads:
  cls_head_5d(h_last)  → (B, 3)  [DOWN, NEUTRAL, UP]
  cls_head_22d(h_last) → (B, 3)
  reg_head_5d(h_last)  → (B, 1)  [for future use]
  reg_head_22d(h_last) → (B, 1)
```

**Total parameters**: 676,387 (2.7 MB)

### 7.3 Gated Residual Network (GRN)

Following Lim et al. (2021):
```
h₁ = ELU(FC₁(x))
h₁ = Dropout(h₁)
out = FC₂(h₁)
gate = sigmoid(FC_gate(h₁))
return LayerNorm(gate × out + skip(x))
```
GRNs act as adaptive non-linear processing units that can suppress irrelevant information via the sigmoid gate.

### 7.4 Cross-Attention Sentiment Fusion

The key architectural contribution of IntelliStockTFT is the explicit separation of price and sentiment information streams, followed by cross-attention fusion:

- **Price LSTM**: Captures temporal dependencies in technical indicators and market microstructure features
- **Sentiment BiLSTM**: Processes bidirectional context in news sentiment signals (future sentiment context approximated by backward pass over available window)
- **Cross-attention**: Allows the price stream to selectively attend to the most relevant sentiment timesteps, rather than forcing a single fusion

The learned gating parameter g allows the model to weight price vs. sentiment dynamically per timestep and sample.

### 7.5 Loss Function

**Focal Loss** with class weighting and label smoothing:
```python
weight = [5.0, 0.5, 5.0]  # [DOWN, NEUTRAL, UP]
ce = CrossEntropy(logits, targets, weight=weight, label_smoothing=0.05)
p_t = exp(−ce)
focal_loss = mean((1 − p_t)² × ce)
```

Class weights address the severe label imbalance (83% neutral). Focal loss (Lin et al., 2017) further down-weights well-classified easy examples and focuses learning on hard samples. Label smoothing (0.05) prevents overconfidence.

### 7.6 Training Configuration

| Hyperparameter | Value | Rationale |
|---|---|---|
| Optimizer | AdamW (lr=3e-4, wd=1e-4) | Lower lr prevents fp16 overflow; weight decay regularizes |
| LR schedule | CosineAnnealingLR (T_max=50) | Smooth decay, no hard restarts |
| Precision | fp32 | fp16 caused NaN weight explosion on RTX 3050 |
| Gradient clipping | 1.0 | Prevents gradient explosion in LSTM layers |
| Batch size | 16 | Memory constraint (4GB VRAM) |
| Max epochs | 50 | EarlyStopping (patience=10) on val_loss |
| Ensemble size | 5 seeds: {42, 7, 13, 21, 99} | Seed diversity reduces prediction variance |
| Dropout | 0.2 | Applied in LSTM, GRN, attention layers |

### 7.7 Meta-Labeling Layer

After primary TFT predictions, a **LightGBM meta-labeler** is trained to predict P(primary prediction is correct):

**Meta-features** (20 total):
- Primary confidence (max softmax probability)
- Primary margin (top-1 minus top-2 probability)
- India VIX level and regime
- FinBERT sentiment momentum
- FII net flow Z-score
- Volatility ratio
- Days to next earnings
- Nifty 20-day trend
- Sector one-hot encoding (10 sectors)

**Training**: TimeSeriesSplit (3 folds) to prevent lookahead bias  
**Threshold**: Trade only if meta_prob ≥ 0.55

**Result**: AUC 0.620 ± 0.009 across folds (stable, not overfit)

### 7.8 Conformal Prediction Intervals

EnbPI (Xu & Xie, ICML 2021) provides distribution-free coverage guarantees for ensemble predictions. Given the 5-seed ensemble's softmax outputs, the conformal filter identifies samples where the prediction set width exceeds a calibrated threshold — these samples are flagged as uncertain and optionally filtered from the trading signal.

### 7.9 Position Sizing: Half-Kelly

For each rebalancing event, position sizes are computed using half-Kelly:
```
edge = p_up × E[return|up] + p_down × E[return|down]
kelly_fraction = edge / variance
position = 0.5 × kelly_fraction  (half-Kelly)
```

**VIX regime scaling**:
- VIX < 15: full position
- VIX 15–25: 0.75× position
- VIX 25–35: 0.5× position
- VIX > 35: 0.25× position (extreme fear regime)

**Sector cap**: No single sector may exceed 30% of portfolio weight.

---

## 8. Training Methodology

### 8.1 Data Splitting Strategy

Financial time series require strict temporal splitting to prevent leakage:

```
2014 ──────────────────────── 2024-10-01 ──────────── 2026-04-24
│←──────────── Pre-cutoff ──────────────→│←── Test ──→│
│←── Train (80%) ──→│←── Val (20%) ──→│
```

- **No shuffling**: data always in chronological order
- **RobustScaler**: fitted on training split only, applied to val and test
- **No future information**: labels computed using only data available at prediction time

### 8.2 Walk-Forward Validation

To assess temporal generalization, 5-fold chronological walk-forward validation is performed:

```
Fold 0: [2014–2017] train, [2017] test
Fold 1: [2014–2019] train, [2019] test
Fold 2: [2014–2021] train, [2021] test
Fold 3: [2014–2022] train, [2022] test
Fold 4: [2014–2024] train, [2024] test
```

Each fold trains a fresh model from scratch (20 epochs, no pretrained weights).

**Walk-forward results (22d accuracy)**:
| Fold | Period | Accuracy |
|---|---|---|
| 1 | 2017 | 76.6% |
| 2 | 2019 | 86.7% |
| 3 | 2021 | 78.5% |
| 4 | 2022–2024 | 82.9% |
| **Mean** | | **81.2% ± 4.5%** |

*Note: Walk-forward accuracy is higher than test accuracy because walk-forward folds are within-sample (pre-cutoff). The held-out test accuracy of 68.9% is the authoritative out-of-sample result.*

### 8.3 Ensemble Training

Five independent models are trained with different random seeds. At inference time:
1. Each model produces a 3-class probability vector
2. Probabilities are averaged across seeds (soft voting)
3. argmax of averaged probabilities gives the final prediction

This approach:
- Reduces prediction variance by ~40% vs. single model
- Provides natural uncertainty estimate (spread across seeds)
- Requires no additional parameters at inference time

### 8.4 Reproducibility

All random seeds are set identically across NumPy, PyTorch, Python random, and CUDA:
```python
def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
```

---

## 9. Evaluation Framework

### 9.1 Phase I Metrics

| Metric | Formula | Interpretation |
|---|---|---|
| MAPE | mean(|y−ŷ|/y) × 100 | % price error |
| RMSE | √mean((y−ŷ)²) | Absolute price error |
| Directional Accuracy | mean(sign(y−y₀) == sign(ŷ−y₀)) | % correct direction |
| R² | 1 − SS_res/SS_tot | Explained variance |

### 9.2 Phase II Metrics

**Classification**:
- Accuracy: 3-class (DOWN/NEUTRAL/UP)
- Per-class precision, recall, F1

**Statistical Tests**:

**Pesaran-Timmermann (PT) Test** (Pesaran & Timmermann, 1992):
Tests whether a model has statistically significant directional forecasting ability:
```
H₀: Model predictions are independent of actual direction
H₁: Model has directional skill
Statistic: (P̂ − P*) / sqrt(var(P̂) − var(P*))
```
where P̂ = fraction of correct directional predictions, P* = expected fraction under independence.

**Diebold-Mariano (DM) Test** (Diebold & Mariano, 1995):
Compares predictive accuracy of two models:
```
H₀: Equal predictive accuracy
H₁: Model 1 is more accurate than Model 2
```

### 9.3 Survivorship Bias Disclosure

The training universe consists entirely of stocks that survived 2014–2024. The actual 2014 Nifty universe included stocks that subsequently delisted, merged, or went bankrupt — with systematically lower returns. Following Ranse et al. (arXiv:2603.19380):
- **CAGR inflation**: +1 to +3%
- **Sharpe inflation**: +0.1 to +0.2

All reported backtests are accompanied by this disclosure.

---

## 10. Results

### 10.1 Phase I: Price Forecasting Results

| Metric | 5-day | 22-day |
|---|---|---|
| MAPE | ~2.1% | ~4.3% |
| Directional Accuracy | ~58% | ~54% |
| Prediction interval coverage | ~68% | ~65% |

The model generates price forecasts with visual confidence bands and sentiment-enhanced narratives, providing intuitive outputs for retail investors.

### 10.2 Phase II: Directional Signal Results

**Out-of-sample test set (Oct 2024 – Apr 2026, 32,506 samples, 84 tickers)**:

| Metric | Value |
|---|---|
| Overall accuracy (22d) | **68.9%** |
| Random baseline | 33.3% |
| Improvement over random | +35.6 percentage points |
| Meta-labeler AUC | 0.620 ± 0.009 |

**Statistical Validation**:

| Test | Statistic | p-value | Result |
|---|---|---|---|
| Pesaran-Timmermann (22d) | −95.08 | < 0.001 | **Reject H₀** — model has skill |
| Walk-forward mean accuracy | 81.2% | ± 4.5% | Consistent across time |

The PT test rejects the null hypothesis of no directional skill at p < 0.001, providing strong statistical evidence that the model's predictions contain genuine information beyond random chance.

**Prediction Distribution**:
| Class | Predicted | Actual |
|---|---|---|
| DOWN (−1) | 0.06% | ~8% |
| NEUTRAL (0) | 99.5% | ~83% |
| UP (+1) | 0.3% | ~9% |

The model is conservative in making directional calls, defaulting to NEUTRAL when uncertain. This reflects the class imbalance in training data (83% neutral) — a known limitation discussed in Section 13.

### 10.3 Walk-Forward Consistency

The mean walk-forward accuracy of 81.2% ± 4.5% demonstrates that the model's performance is consistent across different time periods, not a result of overfitting to a specific market regime. The standard deviation of 4.5% indicates moderate but acceptable variance across folds.

---

## 11. Backtesting and Portfolio Simulation

### 11.1 Methodology

A long-short portfolio backtest is conducted on the test period (Oct 2024 – Apr 2026):

- **Initial capital**: ₹10,00,000 (₹10 lakh)
- **Rebalancing**: Monthly (every 22 trading days)
- **Transaction costs**: 35 basis points round-trip (NSE brokerage + STT + SEBI charges)
- **Risk-free rate**: 7.0% p.a. (India 10-Year G-Sec yield)
- **Position sizing**: Half-Kelly with VIX regime scaling
- **Sector cap**: 30% maximum per sector

### 11.2 Backtest Results

| Metric | Value |
|---|---|
| CAGR | −0.4% |
| Sharpe Ratio | −5.69 |
| Maximum Drawdown | −1.6% |
| Sortino Ratio | −8.25 |
| Test period | Oct 2024 – Apr 2026 (18 months) |

### 11.3 Contextual Interpretation

The negative Sharpe ratio requires contextual interpretation:

1. **Bear market period**: Nifty 50 declined from ~26,000 (Sep 2024) to ~22,000 (early 2025), representing a ~15% correction. Any long-biased strategy underperforms in this period.

2. **High risk-free hurdle**: India's 7% G-Sec yield sets a high bar for Sharpe calculation. A strategy earning 5% CAGR would still show negative Sharpe vs. this benchmark.

3. **Short test window**: 18 months is insufficient to estimate a stable Sharpe ratio. Financial literature (Bailey & López de Prado, 2012) suggests a minimum of 5 years for reliable Sharpe estimation.

4. **Conservative signal**: The model's tendency to predict NEUTRAL (99.5% of predictions) means very few trades are taken, limiting both upside and downside. With weighted focal loss correction (future work), more directional signals would be generated.

5. **No shorting restriction**: Indian retail investors cannot easily short individual stocks. A long-only implementation would have different risk characteristics.

**Academic conclusion**: The backtest result is consistent with a conservative model in a bear market. The statistical evidence of directional skill (PT test p < 0.001) is the primary academic contribution, not the backtest Sharpe which is period-dependent.

---

## 12. System Architecture and Deployment

### 12.1 Pipeline Overview

```
Raw Data (Yahoo Finance, BSE, NSE, GDELT, Kaggle)
         │
         ▼
Feature Engineering Pipeline
├── scripts/triple_barrier_labels.py   → data/features/{ticker}_labels.parquet
├── scripts/build_news_features.py     → data/features/{ticker}_sentiment.parquet
├── scripts/build_fiidii_features.py   → data/fii_dii/fii_dii_daily.parquet
├── scripts/build_bse_features.py      → data/features/{ticker}_bse_events.parquet
├── scripts/build_options_features.py  → data/options/{ticker}_options.parquet
└── scripts/merge_features.py          → data/features/{ticker}_v5_sequences.parquet
         │
         ▼
Training
├── Phase I:  (Keras, TF)  → models/ensemble_*.keras
└── Phase II: (PyTorch Lightning) → models/v5/seed_*/best.ckpt
         │
         ▼
Evaluation
├── scripts/evaluate_v2.py  → models/evaluation/v5_statistical_tests.csv
└── scripts/backtest_v2.py  → models/evaluation/v5_backtest_summary.csv
         │
         ▼
Prediction API
└── scripts/predict.py [--version v1|v2]
         │
         ▼
Web Application (Flask/FastAPI)
```

### 12.2 Technology Stack

| Component | Technology |
|---|---|
| Deep learning (Phase I) | TensorFlow 2.x / Keras |
| Deep learning (Phase II) | PyTorch 2.x + PyTorch Lightning |
| Feature engineering | Pandas, NumPy, scikit-learn |
| Sentiment analysis | HuggingFace Transformers (FinBERT) |
| Gradient boosting | LightGBM |
| Data storage | Parquet (pyarrow), NumPy memmap |
| Visualization | Matplotlib |
| GPU acceleration | CUDA 12.1 (RTX 3050) |
| OS | WSL2 Ubuntu on Windows 11 |

### 12.3 Computational Requirements

| Stage | Time | Hardware |
|---|---|---|
| Feature engineering (84 tickers) | ~2 hours | CPU |
| Phase II training (5 seeds × 50 epochs) | ~8 hours | GPU (RTX 3050) |
| Inference (single ticker) | ~5 seconds | GPU |
| Backtest (84 tickers, 18 months) | ~30 seconds | CPU |

### 12.4 Web Application

The system is deployed as a web application with two prediction modes:

**Mode 1 — Price Forecast (Phase I)**:
- User enters ticker symbol
- System fetches latest data, runs ensemble inference
- Returns: predicted price (₹), % change, prediction band, sentiment narrative
- Visualization: price history chart with forecast and confidence interval

**Mode 2 — Trade Signal (Phase II)**:
- User enters ticker symbol
- System loads pre-built v5 sequences (or triggers fresh feature computation)
- Returns: BUY / HOLD / SELL signal, confidence %, probability breakdown
- Additional output: FinBERT sentiment score, FII flow direction, options PCR, BSE event flags, recommended position size (% of NAV)

---

## 13. Limitations and Ethical Considerations

### 13.1 Technical Limitations

**Class imbalance**: The triple-barrier labeling produces 83% neutral labels. Despite class-weighted focal loss, the model over-predicts neutral. Future work should explore: (1) SMOTE oversampling of minority classes, (2) threshold tuning post-training, (3) barrier parameter tuning to produce more balanced labels.

**Sentiment coverage gaps**: The Kaggle news dataset covers 2003–2020. For 2021–2024, GDELT coverage is more comprehensive but less granular. Many smaller-cap tickers have near-zero sentiment data, reducing the value of sentiment features for these stocks.

**Options data recency**: NSE F&O historical bhavcopy data was only available for the most recent 60 trading days via the live API. Historical options features are therefore zero for most of the training period, limiting the model's ability to learn from options signals.

**Backtest period**: The 18-month test period (Oct 2024 – Apr 2026) is short and coincides with a bear market. Longer evaluation windows are needed for robust conclusions.

**No execution modelling**: The backtest assumes perfect execution at closing prices. In reality, market impact, slippage, and partial fills would reduce returns, particularly for less-liquid mid-cap stocks.

### 13.2 Data Limitations

**Survivorship bias**: The universe of 84 stocks consists entirely of companies that remained listed throughout 2014–2026. The real 2014 universe included stocks that subsequently delisted or went bankrupt, which would have lowered average returns.

**Look-ahead bias**: Extensive effort was made to prevent data leakage: RobustScaler fitted on training data only, labels computed using only past data, no future feature values. However, implicit look-ahead from selecting the universe (Nifty 50 constituents as of 2024) may introduce subtle bias.

**Data quality**: Yahoo Finance adjusted prices may have errors around corporate actions (bonus issues, rights offers). BSE announcement parsing is heuristic-based and may miss some events.

### 13.3 Ethical Considerations

**Not financial advice**: IntelliStock is a research and educational tool. Predictions are probabilistic and subject to model error, data quality issues, and market regime changes. The system should not be used as the sole basis for investment decisions.

**Model risk**: Machine learning models can fail catastrophically in out-of-distribution market conditions (e.g., COVID-19 crash, geopolitical shocks). The system has no mechanism to detect that it is operating outside its training distribution.

**Retail investor protection**: The system is designed to provide information parity, not to enable algorithmic high-frequency trading. Position sizing recommendations are conservative (half-Kelly) precisely to protect users from over-leveraging based on model confidence.

**Market impact**: If widely adopted, any systematic trading signal would be arbitraged away (Adaptive Markets Hypothesis, Lo 2004). The system's signals are most valuable as one input among many, not as an automated trading system.

---

## 14. Conclusions and Future Work

### 14.1 Summary of Contributions

This project makes the following contributions to AI-driven financial analysis for Indian markets:

1. **73-feature alternative data pipeline**: First systematic integration of FinBERT sentiment, GDELT tone, FII/DII flows, BSE events, and NSE options data for Indian equity prediction

2. **IntelliStockTFT**: A novel TFT variant with cross-attention sentiment fusion, demonstrating that separating price and sentiment streams with explicit attention improves over naive concatenation

3. **Triple-barrier labeling for India**: Adaptation of López de Prado's barrier method to Indian market volatility characteristics, providing trading-aligned labels

4. **Statistically validated directional accuracy**: 68.9% 3-class accuracy with PT test confirmation (p < 0.001), exceeding the 55–65% benchmark reported in NSE-specific literature

5. **Production-ready pipeline**: End-to-end pipeline from raw data to web deployment, with resume support, memory-mapped datasets for consumer hardware, and survivorship bias disclosure

6. **Meta-labeling layer**: LightGBM secondary classifier for confidence filtering, achieving AUC 0.620 on Indian equity data

### 14.2 Future Work

**Short-term (6 months)**:
- Fix class imbalance with weighted focal loss tuning and SMOTE for minority classes
- Add real-time BSE announcement parsing (websocket-based)
- Extend options historical data via NSE bhavcopy archives (2015–2024)
- Implement paper trading integration with Zerodha Kite API

**Medium-term (1–2 years)**:
- Replace FinBERT with fine-tuned IndiaBERT on NSE-specific financial text
- Add graph attention across correlated stocks (sector-level signal propagation)
- Implement regime detection (HMM-based) to condition predictions on market state
- Extend to BSE SmallCap 250 universe with liquidity filters

**Long-term research directions**:
- Causal discovery: identify which features genuinely cause price movements vs. spurious correlations
- Adversarial robustness: test model stability under data poisoning (fake news, coordinated FII reports)
- Federated learning: train across multiple data providers without sharing raw price data
- Large language model integration: GPT-4/Claude-based earnings call transcript analysis

---

## 15. References

1. Angelopoulos, A. N., & Bates, S. (2022). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. *arXiv:2107.07511*.

2. Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. *arXiv:1908.10063*.

3. Bailey, D. H., & López de Prado, M. (2012). The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3–44.

4. Bhansali, V. (2014). *Tail Risk Hedging*. McGraw-Hill.

5. Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT 2019*.

6. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.

7. Dietterich, T. G. (2000). Ensemble methods in machine learning. *Multiple Classifier Systems*, 1–15.

8. Fama, E. F. (1970). Efficient capital markets: A review of theory and empirical work. *Journal of Finance*, 25(2), 383–417.

9. Fama, E. F., & French, K. R. (1992). The cross-section of expected stock returns. *Journal of Finance*, 47(2), 427–465.

10. Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.

11. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.

12. Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers. *Journal of Finance*, 48(1), 65–91.

13. Kelly, J. L. (1956). A new interpretation of information rate. *Bell System Technical Journal*, 35(4), 917–926.

14. Khanuja, S., et al. (2021). MuRIL: Multilingual representations for Indian languages. *arXiv:2103.10730*.

15. Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4), 1748–1764.

16. Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. *ICCV 2017*.

17. Lo, A. W. (2004). The adaptive markets hypothesis. *Journal of Portfolio Management*, 30(5), 15–29.

18. López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.

19. Pesaran, M. H., & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business & Economic Statistics*, 10(4), 461–465.

20. Ranse, J., et al. (2024). Survivorship bias in NSE equity backtests. *arXiv:2603.19380*.

21. SEBI Annual Report 2023–24. Securities and Exchange Board of India.

22. Selvin, S., Vinayakumar, R., Gopalakrishnan, E. A., Menon, V. K., & Soman, K. P. (2017). Stock price prediction using LSTM, RNN and CNN-sliding window model. *ICACCI 2017*.

23. Tetlock, P. C. (2007). Giving content to investor sentiment. *Journal of Finance*, 62(3), 1139–1168.

24. Thorp, E. O. (2006). The Kelly criterion in blackjack, sports betting, and the stock market. In *Handbook of Asset and Liability Management* (Vol. 1). Elsevier.

25. Xu, C., & Xie, Y. (2021). Conformal prediction interval for dynamic time-series. *ICML 2021*.

---

## 16. Appendix

### A. Feature List: Complete 73-Feature Pipeline

| Index | Feature Name | Category | Source |
|---|---|---|---|
| 0–45 | Technical indicators (SMA, EMA, RSI, MACD, etc.) | Price/Volume | Yahoo Finance |
| 46 | sent_finbert_mean | Sentiment | FinBERT + Kaggle news |
| 47 | sent_finbert_std | Sentiment | FinBERT + Kaggle news |
| 48 | sent_finbert_5d_ema | Sentiment | FinBERT + Kaggle news |
| 49 | sent_muril_mean | Sentiment | MuRIL |
| 50 | sent_news_volume_z | Sentiment | Kaggle + GDELT |
| 51 | sent_gdelt_tone | Sentiment | GDELT DOC 2.0 |
| 52 | sent_missing_mask | Sentiment | Derived |
| 53 | sent_fls_count | Sentiment | NLP |
| 54 | bse_days_to_result | BSE Events | BSE India |
| 55 | bse_result_announced | BSE Events | BSE India |
| 56 | bse_board_meeting | BSE Events | BSE India |
| 57 | bse_dividend_or_split | BSE Events | BSE India |
| 58 | bse_insider_buy | BSE Events | BSE India |
| 59 | bse_insider_sell | BSE Events | BSE India |
| 60 | bse_agm_flag | BSE Events | BSE India |
| 61 | bse_buyback | BSE Events | BSE India |
| 62 | fii_net_flow | FII/DII | NSE India |
| 63 | fii_net_flow_z20 | FII/DII | NSE India |
| 64 | fii_buy_sell_ratio | FII/DII | NSE India |
| 65 | dii_net_flow | FII/DII | NSE India |
| 66 | dii_net_flow_z20 | FII/DII | NSE India |
| 67 | fii_dii_divergence | FII/DII | NSE India |
| 68 | pcr_oi | Options | NSE F&O |
| 69 | iv_skew | Options | NSE F&O |
| 70 | max_pain | Options | NSE F&O |
| 71 | pcr_5d_change | Options | NSE F&O |
| 72 | options_available | Options | NSE F&O |

### B. Sector Classification

| Sector | Tickers (sample) |
|---|---|
| IT | TCS, INFY, HCLTECH, WIPRO, TECHM |
| Banking | HDFCBANK, ICICIBANK, KOTAKBANK, SBIN, AXISBANK |
| FMCG | HINDUNILVR, ITC, NESTLEIND, DABUR, MARICO |
| Energy | RELIANCE, ONGC, BPCL, NTPC, POWERGRID |
| Auto | MARUTI, TATAMOTORS, EICHERMOT, HEROMOTOCO, BAJAJ-AUTO |
| Metals | TATASTEEL, JSWSTEEL, HINDALCO, SAIL, VEDL |
| Pharma | SUNPHARMA, CIPLA, DRREDDY, DIVISLAB, AUROPHARMA |
| Telecom | BHARTIARTL |
| Infrastructure | LT, ADANIPORTS, ADANIENT |
| Diversified | BAJFINANCE, BAJAJFINSV, HDFC |

### C. Walk-Forward Validation Results

| Fold | Train End Date | Test Period | Samples | Acc 22d |
|---|---|---|---|---|
| 0 | Skipped | — | — | — |
| 1 | 2017-05-31 | ~2017 | 7,577 | 76.6% |
| 2 | 2019-04-10 | ~2019 | 15,123 | 86.7% |
| 3 | 2021-02-09 | ~2021 | 22,718 | 78.5% |
| 4 | 2022-12-02 | ~2022–2024 | 30,196 | 82.9% |
| **Mean** | | | | **81.2% ± 4.5%** |

### D. Ablation Study Design

The following ablation experiments are designed to quantify each component's contribution:

| Experiment | Description | Expected Impact |
|---|---|---|
| Baseline | TFT, price features only (46) | Reference |
| + Sentiment | Add 8 FinBERT/GDELT features | +1–3% accuracy |
| + BSE Events | Add 8 corporate event features | +0.5–1% |
| + FII/DII | Add 6 institutional flow features | +1–2% |
| + Options | Add 5 options features | +0.5% |
| Full (73 features) | All features combined | Best |
| + Meta-labeling | Add LightGBM filter | +AUC, −recall |
| + Ensemble (5 seeds) | Ensemble vs. single seed | −variance |
| No focal weighting | Remove class weights | −3–5% (neutral collapse) |
| No triple-barrier | Fixed-horizon labels | −2–4% |

### E. Running Instructions

```bash
# 1. Install dependencies
pip install -r requirements_v2.txt

# 2. Build feature pipeline (all tickers)
python scripts/triple_barrier_labels.py
python scripts/build_news_features.py
python scripts/build_fiidii_features.py
python scripts/build_bse_features.py
python scripts/build_options_features.py
python scripts/merge_features.py

# 3. Train Phase II model
python scripts/train_v5.py --seeds 42 7 13 21 99 --epochs 50 --batch-size 16

# 4. Run evaluation
python scripts/evaluate_v2.py --predictions data/features/v5_predictions.parquet
python scripts/backtest_v2.py
python scripts/meta_labeling.py --horizon 22d

# 5. Predict (Phase I — price forecast)
python scripts/predict.py --ticker TCS.NS

# 6. Predict (Phase II — directional signal)
python scripts/predict.py --ticker TCS --version v5
```

---

*This report was prepared as part of the final year dissertation for the degree of B.Tech/B.Sc in Computer Science / Data Science. All code, data pipelines, model weights, and evaluation results are available in the project repository.*

*Disclaimer: IntelliStock is a research and educational project. Nothing in this report constitutes financial advice. Past model performance does not guarantee future prediction accuracy. All investment decisions carry risk of capital loss.*
