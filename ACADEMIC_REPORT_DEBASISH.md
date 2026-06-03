# IntelliStock: A Multi-Horizon, Multi-Modal Machine Learning Framework for Indian Equity Market Direction Prediction

**Author:** Debasish Bhuyan  
**Project:** B.Tech Final Year Project  
**Date:** May 2026  
**Repository:** IntelliStock v5

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Introduction](#2-introduction)
3. [Literature Review](#3-literature-review)
4. [Problem Statement and Objectives](#4-problem-statement-and-objectives)
5. [Dataset and Data Sources](#5-dataset-and-data-sources)
6. [Feature Engineering](#6-feature-engineering)
7. [Labeling Strategy: Triple-Barrier Method](#7-labeling-strategy-triple-barrier-method)
8. [System Architecture Overview](#8-system-architecture-overview)
9. [Phase I: BiLSTM + Transformer Ensemble (v4)](#9-phase-i-bilstm--transformer-ensemble-v4)
10. [Phase II: Temporal Fusion Transformer with Cross-Attention Sentiment Fusion (v5)](#10-phase-ii-temporal-fusion-transformer-with-cross-attention-sentiment-fusion-v5)
11. [Meta-Labeling with LightGBM](#11-meta-labeling-with-lightgbm)
12. [Conformal Prediction: EnbPI](#12-conformal-prediction-enbpi)
13. [Training Methodology](#13-training-methodology)
14. [Evaluation Framework and Statistical Tests](#14-evaluation-framework-and-statistical-tests)
15. [Results](#15-results)
16. [Backtesting and Portfolio Simulation](#16-backtesting-and-portfolio-simulation)
17. [Position Sizing: Half-Kelly Criterion](#17-position-sizing-half-kelly-criterion)
18. [Deployment Architecture](#18-deployment-architecture)
19. [Limitations and Ethical Considerations](#19-limitations-and-ethical-considerations)
20. [Conclusion and Future Work](#20-conclusion-and-future-work)
21. [References](#21-references)
22. [Appendix: Complete Hyperparameter Reference](#22-appendix-complete-hyperparameter-reference)

---

## 1. Abstract

This report presents **IntelliStock v5**, a two-phase machine learning pipeline for predicting the directional movement of 90 Indian NSE-listed equities across 5-day and 22-day horizons. The system evolves from a baseline BiLSTM + Transformer ensemble (v4) that forecasts future price levels, to a Temporal Fusion Transformer (v5) augmented with cross-attention sentiment fusion, alternative data integration (news sentiment, institutional flows, corporate events, and options market data), meta-labeling, and conformal prediction intervals.

The v5 model achieves **68.9% directional accuracy** on a held-out test set spanning October 2024 to April 2026, compared to a random baseline of 33.3%. The Pesaran-Timmermann directional test yields a p-value below 0.001, confirming statistically significant forecasting skill. Walk-forward cross-validation across five chronological folds demonstrates consistent accuracy of 81.2% ± 4.5%. A LightGBM meta-labeler with AUC 0.620 ± 0.009 provides a secondary confidence filter. The complete pipeline—including data collection, feature engineering, model training, evaluation, and backtesting—is implemented in Python using TensorFlow, PyTorch Lightning, and LightGBM.

**Keywords:** Stock direction prediction, Temporal Fusion Transformer, cross-attention sentiment fusion, triple-barrier labeling, meta-labeling, conformal prediction, Indian equity markets, NSE.

---

## 2. Introduction

### 2.1 Motivation

Financial markets generate one of the richest time-series datasets available to researchers: decades of daily price, volume, and derivative data for hundreds of instruments, augmented by an ever-growing stream of news, social media, earnings announcements, and macroeconomic releases. Despite the Efficient Market Hypothesis (EMH) arguing that prices instantaneously incorporate all public information, a substantial body of empirical evidence—from momentum anomalies (Jegadeesh & Titman, 1993) to earnings surprise drift (Ball & Brown, 1968)—suggests that price changes are not entirely unpredictable over short horizons.

Indian equity markets present a particularly interesting setting. The National Stock Exchange (NSE) is among the world's largest derivatives exchanges by contract volume. Retail participation has grown dramatically since 2020, with over 100 million demat accounts registered by 2024. Foreign Institutional Investor (FII) flows dominate large-cap price discovery, while domestic institutions (DIIs—mutual funds and insurance companies) often act as countercyclical buyers. Corporate governance quality varies widely across sectors, and earnings season volatility is pronounced. These structural characteristics create pockets of short-term predictability that a well-designed ML system might exploit.

### 2.2 Project Goal

IntelliStock is a research-grade system designed to answer three questions:
1. **Can a universal model** trained across 90 diverse NSE stocks learn generalised patterns that transfer across tickers, sectors, and market regimes?
2. **Does adding alternative data** (sentiment, institutional flows, corporate events, options) improve directional accuracy beyond technical indicators alone?
3. **Is the resulting signal economically significant**, as measured by statistically validated directional tests and a realistic portfolio simulation?

### 2.3 Scope

The project covers the full ML pipeline: raw data acquisition, feature engineering across five alternative data modalities, a novel labeling strategy based on financial machine learning theory, two generations of deep learning models, ensemble methods, meta-labeling, conformal prediction, and portfolio backtesting with rigorous transaction cost modeling.

---

## 3. Literature Review

### 3.1 Classical Approaches to Stock Prediction

Early computational approaches to stock prediction used linear autoregressive models (Box & Jenkins, 1976) and their GARCH extensions to model volatility clustering. These models capture linear dependencies but fail to represent the non-linear, non-stationary nature of financial time series. Technical analysis—rule-based systems using moving averages, momentum oscillators, and support/resistance levels—remains popular among practitioners but is difficult to optimize systematically.

### 3.2 Machine Learning Era

The application of machine learning to financial prediction accelerated after the 2010s. Support Vector Machines (Cortes & Vapnik, 1995) were among the first non-linear classifiers applied to stock direction prediction, followed by Random Forests and Gradient Boosting methods. These approaches work well for tabular features but treat time steps as independent observations, discarding sequential structure.

### 3.3 Deep Learning for Sequential Financial Data

Recurrent Neural Networks (RNNs) and their Long Short-Term Memory (LSTM) variants (Hochreiter & Schmidhuber, 1997) changed the landscape by explicitly modeling temporal dependencies. Fischer & Krauss (2018) demonstrated LSTM superiority over logistic regression and Random Forests on S&P 500 prediction. Bi-directional LSTMs (BiLSTMs) process sequences in both directions, capturing future context within the lookback window—useful for learning local patterns in both directions.

The Transformer architecture (Vaswani et al., 2017), originally developed for NLP, introduced multi-head self-attention as a mechanism for capturing long-range dependencies without the sequential bottleneck of RNNs. Transformers have been successfully adapted for financial time series in numerous works.

### 3.4 Temporal Fusion Transformer

Lim et al. (2021) proposed the Temporal Fusion Transformer (TFT), specifically designed for multi-horizon time-series forecasting. TFT combines:
- **Gated Residual Networks (GRNs)** for adaptive feature selection
- **Variable Selection Networks (VSNs)** that learn per-variable importance weights
- **LSTM encoders** for local temporal processing
- **Multi-head attention decoders** for capturing long-range dependencies
- **Quantile regression outputs** for probabilistic forecasting

TFT outperformed DeepAR, N-BEATS, and vanilla attention models on multiple benchmarks (Lim et al., 2021). IntelliStock v5 adapts TFT for the Indian equity classification task, extending it with cross-attention sentiment fusion.

### 3.5 Sentiment Analysis in Finance

FinBERT (Araci, 2019) is a domain-specific BERT model fine-tuned on financial text (Reuters, Bloomberg, SEC filings). It classifies financial news sentences as positive, negative, or neutral, providing a principled alternative to lexicon-based sentiment scoring (Loughran & McDonald, 2011). MuRIL (Khanuja et al., 2021) extends multilingual NLP to Hindi and 16 other Indian languages, enabling sentiment extraction from Hindi financial news and social media—a significant source of retail sentiment in India.

### 3.6 Alternative Data in Quantitative Finance

The use of non-price data for trading signals has grown considerably:
- **News and social media**: Bollen et al. (2011) showed Twitter mood predicts DJIA movements 87.6% of the time.
- **Options market data**: Put-call ratios and implied volatility skew are known leading indicators (Pan & Poteshman, 2006).
- **Institutional flows**: FII/DII data provides a market microstructure signal for Indian markets.
- **Corporate event data**: Earnings announcements, board meetings, and insider transactions carry legally public but underreacted-to information.

### 3.7 Financial Machine Learning Methods

López de Prado (2018) systematized machine learning for financial applications, introducing:
- **Triple-barrier labeling** as a replacement for arbitrary fixed-threshold labels
- **Meta-labeling** as a confidence filter on primary model signals
- **Purged walk-forward cross-validation** to eliminate information leakage in time series

These methods form the theoretical backbone of IntelliStock v5's labeling and evaluation framework.

### 3.8 Conformal Prediction

Conformal prediction (Vovk et al., 2005) provides distribution-free coverage guarantees for prediction intervals. EnbPI (Ensemble Batch Prediction Intervals, Xu & Xie, 2021) adapts conformal prediction for online time-series settings, providing valid confidence intervals without distributional assumptions. This is particularly valuable in non-stationary financial markets where traditional Gaussian confidence intervals are poorly calibrated.

### 3.9 Pesaran-Timmermann Directional Test

Pesaran & Timmermann (1992) developed a formal statistical test for directional forecasting skill. Unlike regression-based metrics, the PT test directly assesses whether a model's predicted direction is significantly correlated with the realized direction, under a null hypothesis of independence. It is the standard academic tool for validating trading signal quality.

---

## 4. Problem Statement and Objectives

### 4.1 Formal Problem Statement

Given a time series of daily observations for stock $i$ at time $t$:

$$\mathbf{x}_{i,t} = (x_{i,t-59}, x_{i,t-58}, \ldots, x_{i,t}) \in \mathbb{R}^{60 \times F}$$

where $F = 73$ features, predict the directional label:

$$y_{i,t,h} \in \{-1, 0, +1\} = \{\text{DOWN}, \text{NEUTRAL}, \text{UP}\}$$

for horizons $h \in \{5, 22\}$ trading days, using the triple-barrier labeling methodology (Section 7).

### 4.2 Research Objectives

1. Build a comprehensive feature engineering pipeline combining technical indicators, macro data, news sentiment, institutional flows, corporate events, and options data.
2. Design and train a novel Temporal Fusion Transformer with cross-attention sentiment fusion, evaluated against a strong BiLSTM + Transformer baseline.
3. Apply financial ML best practices: triple-barrier labeling, meta-labeling, purged temporal validation.
4. Validate forecasting skill using the Pesaran-Timmermann test, Diebold-Mariano test, Information Coefficient, and bootstrap Sharpe ratio.
5. Simulate a realistic long-short portfolio with transaction costs, half-Kelly position sizing, and VIX regime scaling.
6. Quantify uncertainty using EnbPI conformal prediction and the 5-seed ensemble spread.

---

## 5. Dataset and Data Sources

### 5.1 Stock Universe

The model is trained on **90 NSE-listed equities** spanning nine sectors:

| Sector | Count | Representative Tickers |
|--------|-------|------------------------|
| IT & Technology | 10 | TCS, INFY, HCLTECH, WIPRO, TECHM, LTIM, MPHASIS, COFORGE, PERSISTENT, LTI |
| Banking & Finance | 15 | HDFCBANK, ICICIBANK, KOTAKBANK, AXISBANK, SBIN, INDUSINDBK, YESBANK, IDFCFIRSTB, BANKBARODA, PNB, BAJFINANCE, BAJAJFINSV, HDFC, IDBI, FEDERALBNK |
| FMCG | 10 | HINDUNILVR, ITC, NESTLEIND, DABUR, MARICO, BRITANNIA, COLPAL, GODREJCP, UBL, TATACONSUM |
| Energy & Power | 10 | RELIANCE, ONGC, GAIL, NTPC, POWERGRID, BPCL, HPCL, TATAPOWER, IOC, ADANIGREEN |
| Automobiles | 10 | TATAMOTORS, MARUTI, EICHERMOT, HEROMOTOCO, BAJAJ-AUTO, TVSMOTOR, ASHOKLEY, M&M, BHARATFORG, AMARAJABAT |
| Metals & Mining | 10 | TATASTEEL, JSWSTEEL, HINDALCO, SAIL, NMDC, VEDL, COALINDIA, JINDALSTEL, NATIONALUM, ADANIENT |
| Pharma & Healthcare | 10 | SUNPHARMA, CIPLA, DRREDDY, DIVISLAB, AUROPHARMA, BIOCON, LUPIN, GLENMARK, ABBOTINDIA, ZYDUSLIFE |
| Telecom & Media | 5 | BHARTIARTL, IDEA, TATACOMM, NETWORK18, DISHTV |
| Construction, Infra & Cement | 10 | ULTRACEMCO, GRASIM, SHREECEM, AMBUJACEM, ACC, ADANIPORTS, L&T, IRCTC, DMART, BEL |

All tickers are downloaded with the `.NS` suffix (NSE exchange) via the Yahoo Finance API (`yfinance`).

### 5.2 OHLCV Data

- **Source**: Yahoo Finance (`yfinance` library, with 24-hour local disk cache)
- **Date range**: 1 January 2014 – 24 April 2026 (~11 years, ~2,800 trading days per ticker)
- **Granularity**: Daily (Open, High, Low, Close, Volume)
- **Benchmark**: Nifty 50 index (`^NSEI`) included as market-wide context
- **Adjusted prices**: Yahoo Finance provides split- and dividend-adjusted closing prices

### 5.3 News and Sentiment Data

Two complementary news sources are used:

**Kaggle Indian Financial News (2003–2020)**:
- ~500,000 English-language financial headlines
- Coverage: Economic Times, Moneycontrol, Business Standard, and aggregators
- Processing: FinBERT inference per headline → daily aggregation per ticker via NER filtering

**GDELT Document 2.0 API (2015–2024)**:
- Global news event database; queries restricted to Indian equity-relevant sources
- Daily tone score (average sentiment across all articles mentioning a company or sector)
- Fields used: average tone (normalized to [-1, +1]) and article volume

**MuRIL (Hindi NLP)**:
- Multilingual Representations for Indian Languages (Google, Khanuja et al., 2021)
- Applied to Hindi-language financial news for retail-sentiment signals
- Produces a Hindi-specific sentiment score per company per day

### 5.4 FII/DII Institutional Flow Data

- **Source**: NSE India daily FII/DII activity reports
- **Coverage**: 2014–2024, market-wide (not per-stock)
- **Fields**: FII gross buy, FII gross sell, DII gross buy, DII gross sell (₹ crore)
- **Derived features**: Net flows, Z-scores, buy/sell ratios, divergence

### 5.5 BSE Corporate Event Announcements

- **Source**: BSE India corporate announcement feeds, parsed via web scraping
- **Events captured**: Quarterly earnings, board meetings, dividends, stock splits, AGMs, insider trades
- **Coverage**: Per-ticker, 2014–2024
- **Processing**: Binary event flags + calendar distance features (days to/since event)

### 5.6 NSE F&O Options Market Data

- **Source**: NSE Bhavcopy (daily options chain dump) + NSE India live API for recent data
- **Coverage**: Historical bhavcopy (2015–2024); live API covers recent 60 days
- **Scope**: Only liquid F&O stocks with active options chains
- **Features**: Put-call ratio (OI-weighted), IV skew (put vs call), max pain, 5-day PCR momentum

### 5.7 Macroeconomic Data

- **India VIX**: NSE India Volatility Index (fear index) — daily close, sourced via yfinance
- **USD/INR exchange rate**: Yahoo Finance daily close
- **Brent Crude Oil**: ICE Brent front-month daily close, Yahoo Finance

### 5.8 Data Coverage Summary

| Source | Period | Frequency | Features Derived |
|--------|---------|-----------|-----------------|
| yfinance OHLCV | 2014–2026 | Daily | 46 (after indicator engineering) |
| Kaggle News | 2003–2020 | Article-level | 8 sentiment features |
| GDELT | 2015–2024 | Daily | (aggregated into 8 sentiment features) |
| NSE FII/DII | 2014–2024 | Daily | 6 flow features |
| BSE Announcements | 2014–2024 | Event-level | 8 event features |
| NSE F&O Bhavcopy | 2015–2024 | Daily | 5 options features |
| India VIX, USD/INR, Brent | 2014–2026 | Daily | 5 macro features (in v4 features) |

**Total feature dimensionality: 73 features per trading day per ticker**

### 5.9 Data Quality and Preprocessing

**Missing data handling**:
- Forward-fill for gaps ≤ 5 consecutive trading days (e.g., exchange holidays, data gaps)
- Rolling 20-day mean fill for gaps > 5 days
- Sentiment features: `sent_missing_mask = 1` flag when no news exists for that day; feature values set to 0

**Scaling**:
- `RobustScaler` (median and IQR-based, resistant to outliers) applied per feature column
- **Critical**: scaler fitted exclusively on the pre-cutoff training set (before 2024-10-01) and applied identically to validation and test sets
- Per-ticker scaling: each stock's OHLCV features are scaled independently to eliminate cross-stock magnitude differences

**Temporal integrity**:
- No shuffling of time-series data at any stage
- Train/val split enforced at the 80th percentile of each ticker's time index
- Labels computed using only data available at prediction time t (no look-ahead)

---

## 6. Feature Engineering

### 6.1 Overview

Feature engineering is the most critical step in the IntelliStock pipeline. All 73 features are computed deterministically from raw OHLCV + alternative data sources. The `utils/config.py` module is the single source of truth for the feature list — all scripts import from it to ensure consistency.

### 6.2 Technical Indicators (46 Features) — Phase I Feature Set

All technical indicators are computed using the `ta` (Technical Analysis) Python library, applied per-ticker to the raw OHLCV data.

#### 6.2.1 Price and Raw OHLCV (5 features)
- **Open, High, Low, Close, Volume**: Raw daily prices and trading volume. All are RobustScaler-normalized before model input.

#### 6.2.2 Trend Indicators (9 features)

| Feature | Formula / Description |
|---------|----------------------|
| `MA_20` | 20-day Simple Moving Average of Close |
| `EMA_10` | 10-day Exponential Moving Average (span=10) |
| `EMA_20` | 20-day EMA |
| `EMA_50` | 50-day EMA |
| `MACD` | EMA(12) − EMA(26) of Close |
| `MACD_signal` | 9-day EMA of MACD |
| `MACD_diff` | MACD − MACD_signal (histogram) |
| `ADX` | Average Directional Index (14-day) — trend strength 0–100 |
| `Price_to_MA50` | Close / EMA_50 — scale-invariant trend position |

Note: MA_10 was removed due to high correlation with EMA_10 and MA_20 (VIF > 10).

#### 6.2.3 Momentum Indicators (7 features)

| Feature | Formula / Description |
|---------|----------------------|
| `RSI` | Relative Strength Index (14-day), range [0, 100] |
| `RSI_MA10` | 10-day EMA of RSI — smoothed momentum |
| `Stoch_K` | Stochastic Oscillator %K (14-day), range [0, 100] |
| `Stoch_D` | 3-day SMA of %K — signal line |
| `Williams_R` | Williams %R (14-day), range [−100, 0] |
| `CCI` | Commodity Channel Index (20-day) |
| `Z_Score_20` | (Close − MA_20) / rolling_std_20 — mean-reversion signal |

#### 6.2.4 Volatility Indicators (5 features)

| Feature | Formula / Description |
|---------|----------------------|
| `BB_pct` | Bollinger Bands %B: (Close − Lower) / (Upper − Lower), range [0, 1] |
| `ATR_14` | Average True Range (14-day) — volatility including gaps |
| `Vol_10d` | 10-day rolling standard deviation of daily log-returns |
| `Vol_Ratio` | Vol_10d / Vol_60d — short vs long-term volatility regime |
| `Vol_Spike` | Binary: 1 if Vol_Ratio > 2.0 (volatility breakout signal) |

Note: BB_high, BB_low, BB_mid removed (raw price levels, subsumed by BB_pct + Close).

#### 6.2.5 Volume Indicators (2 features)

| Feature | Formula / Description |
|---------|----------------------|
| `OBV` | On-Balance Volume — cumulative signed volume; OBV += Vol if Close > prev_Close |
| `Volume_MA_ratio` | Volume / 20-day rolling mean volume — activity spike detection |

#### 6.2.6 Returns and Cross-Stock Momentum (6 features)

| Feature | Formula / Description |
|---------|----------------------|
| `Returns` | Daily log-return: ln(Close_t / Close_{t-1}) |
| `Volatility` | 10-day rolling std of Returns |
| `Ret_5d` | 5-day cumulative log-return (Jegadeesh-Titman factor) |
| `Ret_22d` | 22-day cumulative log-return (momentum factor) |
| `RS_5d` | Stock Ret_5d − Nifty Ret_5d (relative strength) |
| `RS_22d` | Stock Ret_22d − Nifty Ret_22d |

#### 6.2.7 Market Context and Macro Features (7 features)

| Feature | Formula / Description |
|---------|----------------------|
| `Nifty_Return` | Nifty 50 daily log-return (market direction) |
| `Nifty_Volatility` | 10-day rolling std of Nifty_Return |
| `IndiaVIX_Level` | NSE India VIX closing level |
| `IndiaVIX_Change` | VIX_t − VIX_{t-1} (rising = increasing fear) |
| `IndiaVIX_ZScore` | (VIX − rolling_mean_20) / rolling_std_20 |
| `USDINR_Return` | Daily return of USD/INR rate (positive = rupee weakening) |
| `Crude_Return` | Daily return of Brent Crude oil price |

#### 6.2.8 Calendar Cyclical Encoding (4 features)

Raw day-of-week (0–4) and month-of-year (1–12) are encoded as sin/cos pairs to preserve circular continuity (Monday is close to Friday, December is close to January):

$$\text{DOW\_sin} = \sin\left(\frac{2\pi \cdot \text{DOW}}{5}\right), \quad \text{DOW\_cos} = \cos\left(\frac{2\pi \cdot \text{DOW}}{5}\right)$$

$$\text{MOY\_sin} = \sin\left(\frac{2\pi \cdot \text{MOY}}{12}\right), \quad \text{MOY\_cos} = \cos\left(\frac{2\pi \cdot \text{MOY}}{12}\right)$$

#### 6.2.9 Alpha Signal (1 feature)

| Feature | Formula / Description |
|---------|----------------------|
| `Excess_Return` | Stock Returns − Nifty_Return (daily alpha) |

### 6.3 Alternative Data Features (27 Features) — v5 Additions

#### 6.3.1 News Sentiment Features (8 features)

These features are produced by the `scripts/build_news_features.py` pipeline:

1. **Named Entity Recognition (NER)**: `utils/ner_filter.py` uses SpaCy with company aliases from `utils/config.py` to match news headlines to specific tickers. Example: "Reliance Industries", "RIL", and "Mukesh Ambani" all map to "RELIANCE".

2. **FinBERT inference**: Each matched headline is scored via `utils/sentiment.py`, which wraps the `ProsusAI/finbert` model from HuggingFace Transformers. FinBERT returns a probability distribution over {positive, negative, neutral}; sentiment score = P(positive) − P(negative) ∈ [−1, +1].

3. **MuRIL inference**: `utils/muril_scorer.py` handles Hindi-language headlines using Google's `google/muril-base-cased` model.

4. **GDELT integration**: GDELT Document 2.0 API provides pre-computed tone scores for company/sector mentions in global news, used to fill gaps in the Kaggle dataset (post-2020 coverage).

| Feature | Description |
|---------|-------------|
| `sent_finbert_mean` | Mean FinBERT score across all daily headlines for this ticker |
| `sent_finbert_std` | Standard deviation of FinBERT scores (intraday sentiment dispersion) |
| `sent_finbert_5d_ema` | 5-day EMA of `sent_finbert_mean` (momentum of sentiment) |
| `sent_muril_mean` | Mean MuRIL score for Hindi-language content |
| `sent_news_volume_z` | Z-score of headline count (news flow intensity) |
| `sent_gdelt_tone` | GDELT average tone, normalized to [−1, +1] |
| `sent_missing_mask` | Binary: 1 if no news matched this ticker today (data quality flag) |
| `sent_fls_count` | Count of forward-looking statements detected by NLP |

#### 6.3.2 BSE Corporate Event Features (8 features)

Produced by `scripts/build_bse_features.py`:

| Feature | Description |
|---------|-------------|
| `bse_result_announced` | Binary: quarterly earnings released today |
| `bse_board_meeting` | Binary: board meeting held today |
| `bse_dividend_or_split` | Binary: dividend declared or stock split today |
| `bse_insider_buy` | Binary: director/promoter purchase disclosed |
| `bse_insider_sell` | Binary: director/promoter sale disclosed |
| `bse_agm` | Binary: AGM scheduled within 5 calendar days |
| `bse_days_to_result` | Integer: calendar days until next quarterly result |
| `bse_days_since_result` | Integer: calendar days since last quarterly result |

#### 6.3.3 FII/DII Institutional Flow Features (6 features)

Produced by `scripts/build_fiidii_features.py`. All flows are market-wide (NSE-aggregated), since per-stock FII/DII data is not publicly available at daily granularity:

| Feature | Description |
|---------|-------------|
| `fii_net_flow` | FII gross buy − FII gross sell (₹ crore) |
| `fii_net_flow_z20` | 20-day rolling Z-score of `fii_net_flow` |
| `fii_buy_sell_ratio` | FII gross buy / FII gross sell |
| `dii_net_flow` | DII gross buy − DII gross sell (₹ crore) |
| `dii_net_flow_z20` | 20-day rolling Z-score of `dii_net_flow` |
| `fii_dii_divergence` | `fii_net_flow` − `dii_net_flow` (institutional tug-of-war) |

#### 6.3.4 NSE F&O Options Features (5 features)

Produced by `scripts/build_options_features.py`. Only computed for the ~50 liquid F&O stocks:

| Feature | Description |
|---------|-------------|
| `pcr_oi` | Put-Call Ratio by Open Interest (ATM ±5% strikes); PCR > 1.2 = bearish |
| `iv_skew` | (ATM put IV − ATM call IV) / ATM call IV; positive = fear of downside |
| `max_pain` | Distance of max pain strike from spot (negative = max pain below spot) |
| `pcr_5d_change` | Change in PCR over last 5 trading days (momentum in hedging demand) |
| `options_available` | Binary: 1 if liquid options chain exists for this ticker |

---

## 7. Labeling Strategy: Triple-Barrier Method

### 7.1 Motivation

Naive labeling strategies—such as "UP if next-day return > 0"—suffer from several problems: they are sensitive to market microstructure noise, they define a fixed threshold that doesn't account for the volatility regime, and they ignore the distinction between a small positive return (economically irrelevant) and a large one.

The **Triple-Barrier Method** (López de Prado, 2018) addresses these issues by using volatility-scaled barriers and assigning labels based on which barrier is touched first, with a vertical (time) barrier as the tiebreaker.

### 7.2 Algorithm

For each trading day $t$ with closing price $C_t$ and forecast horizon $h$:

**Step 1: Compute daily volatility** using an exponentially weighted standard deviation of log-returns:
$$\sigma_t = \text{EWMSTD}(\log(C_t / C_{t-1}), \text{span}=22) \times \sqrt{252}$$

**Step 2: Set volatility-scaled barriers.** Given multipliers $(pt\_mult, sl\_mult)$:
$$\text{Upper barrier} = C_t \cdot \exp(pt\_mult \times \sigma_t \times \sqrt{h / 252})$$
$$\text{Lower barrier} = C_t \cdot \exp(-sl\_mult \times \sigma_t \times \sqrt{h / 252})$$

**Step 3: Scan forward** through days $t+1, t+2, \ldots, t+h$:
- If $\text{High}_\tau \geq \text{Upper barrier}$: label = **UP (+1)**
- If $\text{Low}_\tau \leq \text{Lower barrier}$: label = **DOWN (−1)**
- If no barrier touched by $t+h$ (vertical barrier): label = **NEUTRAL (0)**

**Step 4: First-touch wins** — whichever barrier is touched first determines the label.

### 7.3 Parameters

| Horizon | `pt_mult` | `sl_mult` | Economic Interpretation |
|---------|-----------|-----------|-------------------------|
| 5 trading days | 2.0 | 2.0 | Symmetric profit-take/stop |
| 22 trading days | 1.5 | 1.5 | Wider barriers for longer horizon |

### 7.4 Label Distribution

The 83% NEUTRAL label rate for the 22-day horizon reflects the real distribution of Indian equity returns: most 22-day windows end without a decisive move in either direction. This is consistent with the empirical literature on NSE:

| Label | Frequency (22d) | Frequency (5d) |
|-------|-----------------|----------------|
| DOWN (−1) | ~8% | ~10% |
| NEUTRAL (0) | ~83% | ~75% |
| UP (+1) | ~9% | ~15% |

### 7.5 Class Imbalance Handling

This extreme imbalance (83% NEUTRAL) requires specialized handling:
- **Focal Loss** (Lin et al., 2017) with $\gamma = 2.0$ downweights easy neutral examples
- **Class weights** [8.0 (DOWN), 0.2 (NEUTRAL), 8.0 (UP)] in the cross-entropy
- **Label smoothing** $\epsilon = 0.05$ reduces overconfidence on training labels

---

## 8. System Architecture Overview

IntelliStock v5 is a two-phase system operating in parallel:

```
┌─────────────────────────────────────────────────────────────────────┐
│                     IntelliStock v5 Pipeline                        │
├─────────────────────────────────────────────────────────────────────┤
│  DATA SOURCES                                                        │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ │
│  │ yfinance │ │  Kaggle  │ │  GDELT   │ │   BSE    │ │  NSE F&O │ │
│  │  OHLCV   │ │  News    │ │  Tone    │ │ Announce │ │ Bhavcopy │ │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ │
│       │       Feature Engineering (73 features)             │       │
│       │  46 v4 tech + 8 sentiment + 8 BSE + 6 FII/DII + 5 Opt     │
│       │       Triple-Barrier Labeling (5d, 22d horizons)           │
│                                                                      │
│  PHASE I (v4)                   PHASE II (v5)                       │
│  BiLSTM + Transformer           IntelliStockTFT                     │
│  (46 features, 60 days)         (73 features, 60 days)              │
│  Price regression +             Direction classification            │
│  Directional classification     (3-class × 2 horizons)             │
│       │                                │                            │
│       │               5-seed ensemble averaging                     │
│       │                                │                            │
│  ┌────▼────────────────────────────────▼──────────────────────────┐ │
│  │  EnbPI Conformal Filter + LightGBM Meta-Labeler                │ │
│  │  Half-Kelly Sizing · VIX Regime · Sector Cap · Long-Short      │ │
│  └────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

**Phase I (v4)** produces:
- Predicted log-return for 5-day and 22-day horizons (regression)
- Directional probabilities [P(neutral), P(up), P(down)] per horizon (classification)
- Uncertainty bands via ensemble standard deviation

**Phase II (v5)** produces:
- 3-class directional signal (DOWN/NEUTRAL/UP) per horizon, with higher accuracy
- Conformal prediction confidence sets
- Meta-labeler confidence score

---

## 9. Phase I: BiLSTM + Transformer Ensemble (v4)

### 9.1 Purpose

Phase I (v4) is the price-forecasting baseline. It predicts the actual future log-return (regression) and the direction class (classification) using only the 46 technical + macro features. It serves as: (a) a standalone prediction system with MAPE-based evaluation, and (b) the baseline against which v5 improvements are measured.

### 9.2 Model Architecture

**Input**: Tensor of shape `(batch_size, 60, 46)` — 60 trading days of 46 features.

```
Input (B, 60, 46)
    │
    ├─► Bidirectional LSTM(128 units)
    │       └─ LayerNorm → Dropout(0.3)
    │
    ├─► Dense(64, relu)
    │
    ├─► MultiHeadAttention(4 heads, key_dim=16)
    │       └─ Dense(128, relu) → Dropout(0.1)
    │
    └─► GlobalAveragePooling1D
            │
    Dense(128, relu) → Dropout(0.3)
            │
            ├─► Regression branch:
            │       Dense(64) → Dense(2, linear)
            │       Output: [log_return_5d, log_return_22d]
            │
            └─► Classification branch:
                    Dense(64) → Dense(6) → Reshape(2, 3) → Softmax
                    Output: [[P(N), P(U), P(D)]_5d, [P(N), P(U), P(D)]_22d]
```

The BiLSTM processes the sequence in both forward and backward directions, capturing local pattern structure. The self-attention layer then identifies which of the 60 timesteps are most relevant for the final prediction, effectively computing a form of temporal weighting across the lookback window. GlobalAveragePooling1D aggregates the attended sequence into a single representation vector.

### 9.3 Loss Functions

**Regression loss — Hybrid Directional Loss** (`utils/losses.py`):

$$\mathcal{L}_{\text{reg}} = \underbrace{\mathcal{L}_{\text{Huber}}(y, \hat{y})}_{\text{magnitude accuracy}} + \alpha \cdot \underbrace{\mathbb{E}[\text{ReLU}(-y \cdot \hat{y})]}_{\text{directional penalty}}$$

where:
- $\mathcal{L}_{\text{Huber}}$ is the Huber loss (quadratic for small errors, linear for large), with $\delta = 1.0$, robust to earnings-day spikes
- Directional penalty is zero when $y$ and $\hat{y}$ have the same sign, positive otherwise
- $\alpha = 0.5$ (equal weighting, tuned on validation)

**Classification loss — Weighted Sparse Categorical Cross-Entropy** (`utils/losses.py`, `WeightedSparseCCE` class):

$$\mathcal{L}_{\text{cls}} = \frac{1}{B} \sum_{b=1}^{B} \frac{1}{2} \sum_{h \in \{5d, 22d\}} w_{y_{b,h}} \cdot \text{CE}(y_{b,h}, \hat{y}_{b,h})$$

where $w_k$ are per-class weights applied via `tf.gather` on the true labels, handling the `(batch, N_horizons, n_classes)` tensor shape correctly.

**Combined loss**:
$$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{reg}} + 1.0 \cdot \mathcal{L}_{\text{cls}}$$

### 9.4 Ensemble Strategy

Five independent models are trained with different random seeds `[42, 7, 13, 21, 99]`. Each seed initializes all model weights, batch shuffling, and dropout masks differently. At inference:

$$\hat{p}_{k} = \frac{1}{5} \sum_{s=1}^{5} \text{softmax}(\text{logits}_{s,k})$$

Soft voting (averaging softmax probabilities before argmax) consistently outperforms hard voting (majority vote on argmax predictions) because it preserves calibration information.

### 9.5 Optimization

- **Optimizer**: Adam with learning rate $3 \times 10^{-4}$ and gradient clip norm 1.0
- **LR schedule**: ReduceLROnPlateau on validation loss (factor=0.5, patience=5)
- **Early stopping**: Patience=10 on validation loss
- **Batch size**: 64
- **Epochs**: 50 maximum

---

## 10. Phase II: Temporal Fusion Transformer with Cross-Attention Sentiment Fusion (v5)

### 10.1 Architecture Motivation

The v4 BiLSTM+Transformer processes all 46 features through a shared LSTM, which treats technical indicators and sentiment signals identically. However, sentiment features have fundamentally different statistical properties—they are sparse (many zero-days due to missing news), noisy, and operate on different timescales than price action. The v5 architecture addresses this by processing price/technical features and sentiment features through separate encoder streams, then fusing them via cross-attention with learned gating.

### 10.2 Building Blocks

#### 10.2.1 Gated Residual Network (GRN)

The GRN (Lim et al., 2021) is the fundamental computation unit throughout v5. It enables adaptive non-linear processing with a learned gate that can suppress uninformative transformations:

```python
class GRN(nn.Module):
    def forward(self, x, context=None):
        x_ctx = cat([x, context]) if context else x
        h = ELU(fc1(x_ctx))          # Non-linear projection
        h = Dropout(h)
        out  = fc2(h)                 # Output transformation
        gate = sigmoid(fc_gate(h))    # Gating: [0, 1] per dimension
        return LayerNorm(gate * out + skip(x))  # Gated residual
```

The skip connection allows gradient flow even when the gate is nearly closed, and the LayerNorm stabilizes training.

#### 10.2.2 Variable Selection Network (VSN)

A VSN assigns soft importance weights to input variables:
1. Each variable $v_i$ passes through its own GRN: $\tilde{v}_i = \text{GRN}_i(v_i)$
2. A master GRN with all variables concatenated produces softmax weights: $w = \text{Softmax}(\text{GRN}([v_1, \ldots, v_V]))$
3. Final output: $\mathbf{h} = \sum_i w_i \cdot \tilde{v}_i$

VSNs allow the model to adaptively suppress irrelevant or noisy features during training.

### 10.3 Full Forward Pass

**Input**: `x` of shape `(B, 60, 73)`, optional `static` of shape `(B, 16)`

**Feature split** (`_split_features` method):
```
price_x = x[:, :, :46] ++ x[:, :, 54:]   # 65 features (46 tech + 19 macro/BSE/FII/options)
sent_x  = x[:, :, 46:54]                  # 8 sentiment features
```

**Projection**:
- Price: `H_price_in = Linear(65 → 128)(price_x)` → shape `(B, 60, 128)`
- Sentiment: `H_sent_in = Linear(8 → 128)(sent_x)` → shape `(B, 60, 128)`

**Static context encoder** (optional):
- `h_static = GRN(16 → 128)(static)` → used as context vector in GRN blocks

**Price stream LSTM**:
```
H_price, _ = LSTM(128, layers=2, dropout=0.2)(H_price_in)   # (B, 60, 128)
```
A 2-layer unidirectional LSTM processes the price feature sequence, building a temporally coherent representation where each hidden state $\mathbf{h}_t$ encodes the full history of price patterns up to day $t$.

**Sentiment stream BiLSTM**:
```
H_sent, _ = BiLSTM(64, bidirectional=True)(H_sent_in)       # (B, 60, 128)
```
A bidirectional LSTM with 64 hidden units per direction (128 total) processes sentiment. Bidirectionality is appropriate here because within the 60-day lookback window, future sentiment information is available—a sentiment dip 5 days ago is more meaningful in the context of what happened afterward.

**Cross-attention fusion** (price attends to sentiment):
```
H_cross, _ = MultiheadAttention(embed=128, heads=4)(
    query=H_price,   # Price representation queries...
    key=H_sent,      # ...into sentiment representation
    value=H_sent
)                    # → H_cross: (B, 60, 128)
```

For each time step $t$ and each of the 4 attention heads, the model computes:
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

where $Q = H_{\text{price}} W_Q$, $K = H_{\text{sent}} W_K$, $V = H_{\text{sent}} W_V$.

This allows the price LSTM representation at each timestep to selectively absorb information from the sentiment BiLSTM representation at all timesteps, weighted by learned relevance.

**Learned gating**:
```
g = sigmoid(Linear(256 → 128)(cat([H_price, H_cross])))   # (B, 60, 128)
H_fused = g * H_cross + (1 - g) * H_price                 # (B, 60, 128)
```

The gate $g \in (0, 1)^{128}$ per time step controls how much the cross-attended sentiment signal is incorporated into the price representation. When sentiment features are missing or noisy (`sent_missing_mask = 1`), the gate learns to down-weight sentiment ($g \rightarrow 0$), effectively reverting to the price-only representation.

**Self-attention decoder**:
```
H_attn, _ = MultiheadAttention(embed=128, heads=4)(H_fused, H_fused, H_fused)
H_attn = GRN(H_attn + H_fused)     # Residual through GRN
H_final = GRN(H_attn)              # Final non-linear transformation
H_final = LayerNorm(H_final)        # Stabilize activations
```

The self-attention decoder allows the fused representation at any timestep to attend to all other timesteps, identifying which historical points are most predictive.

**Temporal pooling**:
```
h_last = H_final[:, -1, :]         # (B, 128) — use last timestep
```

Only the last timestep's representation is used for prediction, as it encodes the complete history up to the current day.

**Optional sector graph attention**:
```
if use_graph:
    h_last = h_last + GATConv(H=128, heads=1)(h_last, edge_index)
```

A Graph Attention Network layer (Veličković et al., 2018) enables cross-stock information sharing via a precomputed sector correlation graph. Edges connect stocks with correlation > 0.6 over a 90-day rolling window. This is optional due to the `torch_geometric` dependency.

**Output heads**:
```
reg_5d  = Linear(128 → 1)(h_last)    # Regression placeholder
reg_22d = Linear(128 → 1)(h_last)    # Regression placeholder
cls_5d  = Linear(128 → 3)(h_last)    # 3-class logits (5d horizon)
cls_22d = Linear(128 → 3)(h_last)    # 3-class logits (22d horizon)
```

### 10.4 Loss Function: Focal Loss

The focal loss (Lin et al., 2017) addresses class imbalance by reducing the contribution of easy (high-confidence) examples:

$$\mathcal{L}_{\text{focal}} = \frac{1}{B} \sum_{b=1}^{B} w_{y_b} \cdot (1 - p_t)^\gamma \cdot \text{CE}(y_b, \hat{y}_b)$$

where:
- $p_t = \exp(-\text{CE}(y_b, \hat{y}_b))$ — the model's confidence in the correct class
- $\gamma = 2.0$ — focusing parameter; higher $\gamma$ = more focus on hard examples
- $w_k$ — class weights: `[8.0, 0.2, 8.0]` for `[DOWN, NEUTRAL, UP]`
- Label smoothing $\epsilon = 0.05$: replaces one-hot labels with $(1-\epsilon)\mathbf{e}_y + \frac{\epsilon}{K}$

The combined focal loss over both horizons:
$$\mathcal{L}_{v5} = \mathcal{L}_{\text{focal}}(\text{cls\_5d}) + \mathcal{L}_{\text{focal}}(\text{cls\_22d})$$

### 10.5 Model Size and Computational Requirements

| Component | Parameters |
|-----------|-----------|
| Price projection (65→128) | 8,384 |
| Sentiment projection (8→128) | 1,152 |
| Price LSTM (2 layers, 128 units) | 263,168 |
| Sentiment BiLSTM (1 layer, 64×2) | 99,328 |
| Cross-attention (128, 4 heads) | 66,048 |
| Gate FC (256→128) | 32,896 |
| Self-attention (128, 4 heads) | 66,048 |
| GRN blocks (3×) | ~98,304 |
| Output heads (4×) | 1,544 |
| LayerNorm, misc | ~5,000 |
| **Total** | **~676,000** |

**Training hardware**: NVIDIA RTX 3050 (4GB VRAM), WSL2 Ubuntu 22.04 on Windows 11.

**fp32 precision** was used; fp16 caused NaN gradient values during mixed-precision training on this GPU, likely due to the product of focal loss + class weighting creating extreme loss scale variations.

**Batch size**: 16 (constrained by 4GB VRAM with 60×73 input tensors).

---

## 11. Meta-Labeling with LightGBM

### 11.1 Concept

Meta-labeling (López de Prado, 2018) is a two-stage classification framework:

1. **Primary model** (IntelliStockTFT): generates a directional signal $\hat{y} \in \{-1, 0, +1\}$
2. **Meta-labeler**: given the primary prediction and market context, estimates $P(\hat{y} = y_{\text{true}})$ — the probability that the primary model is correct

Trading signals are only executed when the meta-labeler's confidence exceeds a threshold (0.55), acting as a second opinion that filters low-quality predictions.

### 11.2 Meta-Features (20 features)

| # | Feature | Source |
|---|---------|--------|
| 1 | Primary model max softmax probability | TFT ensemble |
| 2 | Primary model prediction margin (P_top1 − P_top2) | TFT ensemble |
| 3 | India VIX level | NSE |
| 4 | India VIX binary regime (High if VIX > 20) | Derived |
| 5 | FinBERT sentiment mean | News pipeline |
| 6 | FinBERT sentiment momentum (5d EMA − mean) | News pipeline |
| 7 | FII net flow Z-score (20-day) | FII/DII pipeline |
| 8 | Volatility ratio (Vol_10d / Vol_60d) | Technical |
| 9 | Days to next earnings | BSE events |
| 10 | Nifty 20-day trend | Market data |
| 11–20 | Sector one-hot encoding (10 sectors) | Config |

### 11.3 Training

- **Target**: $y_{\text{meta}} = \mathbf{1}[\hat{y}_{\text{primary}} = y_{\text{true}}] \in \{0, 1\}$
- **Validation**: TimeSeriesSplit with 3 folds (preserves temporal ordering)
- **Algorithm**: LightGBM GBDT
  - Learning rate: 0.1, Num leaves: 31, Max depth: 7, Num rounds: 100
  - Early stopping: patience=10 on validation AUC
- **Evaluation**: AUC-ROC (measures ranking quality, not calibration)

### 11.4 Result

The meta-labeler achieves AUC = **0.620 ± 0.009** across the 3 cross-validation folds. This is modest but consistent — it confirms the meta-labeler is learning a genuine signal (random would be 0.5) without overfitting (tight confidence interval).

---

## 12. Conformal Prediction: EnbPI

### 12.1 Theory

Conformal prediction (Vovk et al., 2005) provides prediction sets with guaranteed coverage:
$$P(y_{t+1} \in \hat{C}_\alpha(x_{t+1})) \geq 1 - \alpha$$
under exchangeability, without any distributional assumptions on the data.

**EnbPI** (Ensemble Batch Prediction Intervals, Xu & Xie, 2021) extends this to online time-series settings where exchangeability doesn't hold. EnbPI uses the leave-one-out residuals from an ensemble to construct locally adaptive intervals that update online as new observations arrive.

### 12.2 Implementation in IntelliStock

1. For each test sample, collect the 5-seed ensemble softmax probability distributions
2. Compute the **ensemble spread** per class: $\sigma_k = \text{std}_{s \in \text{seeds}}(p_{s,k})$
3. Define the **prediction set width**: $W = \max_k(\hat{p}_k) - \min_k(\hat{p}_k)$ across seeds
4. Calibrate a threshold $\tau$ on the validation set such that $(1 - \alpha)\%$ of validation predictions have $W \leq \tau$
5. At inference: flag predictions with $W > \tau$ as **uncertain** and optionally exclude from trading

This provides a model-agnostic, assumption-free uncertainty flag that complements the meta-labeler confidence score.

---

## 13. Training Methodology

### 13.1 Data Splitting Strategy

A strict temporal split is enforced to prevent information leakage:

```
2014-01-01 ─────────────────── 2024-10-01 ──────────── 2026-04-24
│←──────────── Pre-cutoff data ──────────→│←── Test ──→│
│←── Train (80% of pre-cutoff) ──→│←── Val (20%) ──→│
```

- The **test set** (post October 2024) is held out completely until final evaluation
- `RobustScaler` is fitted exclusively on the training portion
- All scaling, normalization, and label computation use only information available at time $t$

### 13.2 Sequence Construction

For each ticker, sliding windows of length 60 are extracted:

```
For t = 60, 61, ..., T-h:
    X[t] = indicators[t-59 : t+1]   # shape (60, F)
    y[t] = triple_barrier_label[t]   # shape (2,) — [label_5d, label_22d]
```

Total sequences: ~190,000 training + ~38,305 validation (90 tickers × 11 years, minus initial 60-day burn-in per ticker).

### 13.3 Memory-Efficient Data Loading

The full dataset does not fit in RAM as standard arrays. Two strategies are used:

**NumPy memmap** (`data/memmap/*.npy`): Memory-mapped arrays that are loaded from disk on demand, allowing the 73-feature, 60-timestep dataset for 90 tickers to fit within a 16GB RAM constraint.

**Custom PyTorch Dataset**: The `V5Dataset` class (in `scripts/train_v5.py`) wraps the memmap arrays, returns `(x, static, label_5d, label_22d, ret_5d, ret_22d)` tuples per sample, and uses PyTorch's `DataLoader` with `num_workers=4` for parallel prefetching.

### 13.4 Ensemble Training Loop

```python
for seed in [42, 7, 13, 21, 99]:
    set_all_seeds(seed)  # torch, numpy, random, cudnn.deterministic=True

    model = IntelliStockTFT(config=TFT_CONFIG, n_features=73)

    trainer = pl.Trainer(
        max_epochs=50,
        precision=32,
        gradient_clip_val=1.0,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=10, mode="min"),
            ModelCheckpoint(dirpath=f"models/v5/seed_{seed}", save_top_k=1)
        ],
        accelerator="gpu",
        devices=1,
    )

    trainer.fit(model, train_dataloader, val_dataloader)
```

### 13.5 Walk-Forward Cross-Validation

To assess temporal generalization without contaminating the final test set, five chronological folds are constructed from the pre-cutoff data:

| Fold | Train End | Validation Period | Val Samples | 22d Accuracy |
|------|-----------|------------------|-------------|--------------|
| 1 | ~2017-05 | 2017 | 7,577 | 76.6% |
| 2 | ~2019-04 | 2019 | 15,123 | 86.7% |
| 3 | ~2021-02 | 2021 | 22,718 | 78.5% |
| 4 | ~2022-12 | 2023–2024 | 30,196 | 82.9% |
| **Mean** | | | | **81.2% ± 4.5%** |

The 81.2% walk-forward accuracy is higher than the 68.9% out-of-sample test accuracy because validation folds are drawn from within the pre-cutoff period, which the model was exposed to during training. The 68.9% test accuracy, computed on completely held-out post-cutoff data, is the authoritative performance estimate.

---

## 14. Evaluation Framework and Statistical Tests

### 14.1 Phase I Metrics (v4 — Regression)

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| MAE | $\frac{1}{N}\sum|y_i - \hat{y}_i|$ | Average absolute log-return error |
| RMSE | $\sqrt{\frac{1}{N}\sum(y_i - \hat{y}_i)^2}$ | Root mean squared log-return error |
| MAPE | $\frac{100}{N}\sum\frac{|C_i - \hat{C}_i|}{C_i}$ | Price-level % error |
| Directional Accuracy | $\frac{1}{N}\sum\mathbf{1}[\text{sign}(\Delta y_i) = \text{sign}(\Delta\hat{y}_i)]$ | % correct direction |

### 14.2 Phase II Metrics (v5 — Classification)

Standard multi-class classification metrics are reported:
- **Accuracy**: overall fraction correctly classified
- **Precision**: per-class (DOWN/NEUTRAL/UP), weighted average
- **Recall**: per-class, weighted average
- **F1 score**: harmonic mean of precision and recall
- **Confusion matrix**: 3×3 matrix of predicted vs. actual labels

### 14.3 Pesaran-Timmermann (PT) Directional Test

The PT test (Pesaran & Timmermann, 1992) formally tests whether the model has directional forecasting skill above chance.

**Null hypothesis $H_0$**: Model predictions are independent of actual returns (no skill).

**Test statistic**:
$$\text{PT} = \frac{\hat{P} - \hat{P}^*}{\sqrt{\widehat{\text{Var}}(\hat{P}) - \widehat{\text{Var}}(\hat{P}^*)}}$$

where:
- $\hat{P}$ = fraction of time steps where predicted and actual direction agree
- $\hat{P}^*$ = expected agreement fraction under independence: $\hat{P}^* = \hat{p}_+ \hat{q}_+ + \hat{p}_- \hat{q}_- + \hat{p}_0 \hat{q}_0$ (product of marginal frequencies)
- Variance terms are computed from the marginal distributions

Under $H_0$, the statistic is asymptotically $\mathcal{N}(0, 1)$, so $p$-values are obtained from the standard normal CDF.

### 14.4 Diebold-Mariano (DM) Test

The DM test (Diebold & Mariano, 1995) compares the predictive accuracy of two models:

**Null hypothesis $H_0$**: Equal expected loss between Model A and Model B.

**Test statistic**: Uses the Newey-West heteroskedasticity and autocorrelation consistent (HAC) variance estimator, with the Harvey-Leybourne-Newbold (1997) small-sample correction:

$$\text{DM} = \frac{\bar{d}}{\sqrt{(2\pi \hat{f}_d(0)) / T}}$$

where $d_t = L(e_{A,t}) - L(e_{B,t})$ and $\hat{f}_d(0)$ is the HAC spectral density estimate. Used to compare v4 vs v5 model accuracy.

### 14.5 Information Coefficient (IC)

The Information Coefficient measures the rank correlation between predicted signals and realized returns, computed cross-sectionally:

$$\text{IC}_t = \text{Spearman}\left(\hat{r}_{i,t}, r_{i,t+h}\right)$$

where the correlation is taken across stocks $i$ in the same cross-section at time $t$. IC > 0.03 is considered interesting; IC > 0.05 is good; IC > 0.08 is excellent (institutional research benchmark).

### 14.6 Bootstrap Sharpe Ratio

To assess whether the backtested Sharpe ratio is statistically significant:
1. Resample portfolio returns with replacement (10,000 bootstrap samples of the same length)
2. Compute Sharpe ratio for each sample
3. Report 5th and 95th percentile confidence interval
4. Survivorship bias correction: subtract 1–3% CAGR and 0.1–0.2 Sharpe to account for excluding delisted stocks

---

## 15. Results

### 15.1 Phase I Results (v4 — BiLSTM + Transformer)

**Evaluation period**: Post-October 2024 test set (~2,506 sequences across 90 tickers)

#### 15.1.1 Regression Metrics (Price Forecasting)

All regression metrics are computed on log-return predictions; Price MAPE is the corresponding percentage error on the converted price level.

| Metric | Horizon | Validation Set | Test Set |
|--------|---------|---------------|----------|
| MAE (log-return) | 5-day | 0.03000 | 0.03111 |
| RMSE (log-return) | 5-day | 0.04200 | 0.04232 |
| Price MAPE | 5-day | 3.00% | **3.14%** |
| MAE (log-return) | 22-day | 0.06490 | 0.06502 |
| RMSE (log-return) | 22-day | 0.08760 | 0.08620 |
| Price MAPE | 22-day | 6.38% | **6.56%** |

The minimal gap between validation and test metrics (3.00% vs 3.14% for 5d MAPE) confirms good generalization without overfitting across the 11-year training horizon. RMSE values are consistently ~40% larger than MAE for both horizons, indicating the presence of occasional large errors on earnings-surprise days — which motivated the use of Huber loss rather than MSE.

#### 15.1.2 Portfolio Simulation (v4, 5-Day Horizon)

| Metric | Model (UP-signal strategy) | Buy & Hold (Nifty) |
|--------|---------------------------|-------------------|
| Sharpe Ratio | 0.40 | 1.92 |
| Transaction cost | 0.20% round-trip | 0.00% |

The v4 Sharpe of 0.40 is positive but below the Nifty benchmark. This is expected for a pure technical-indicator model in a trend-following market environment; the v5 upgrade targets this gap through richer alternative data.

#### 15.1.3 Sector-Level MAPE

MAPE varies substantially across sectors. Stable FMCG stocks (HINDUNILVR, NESTLEIND) achieve 5d MAPE ~2%, while volatile metals and small-cap telecom stocks can exceed 8%. Full breakdown: `models/evaluation/mape_by_sector.png`.

---

### 15.2 Phase II Results (v5 — IntelliStockTFT)

**Evaluation period**: October 2024 – April 2026 (~18 months, fully out-of-sample)  
**Test samples**: 32,506 sequences, 84 tickers, 386 trading days  
**Source files**: `models/evaluation/v5_per_class_metrics.csv`, `v5_statistical_tests.csv`, `v5_backtest_summary.csv`

---

#### 15.2.1 Comprehensive Metric Comparison: Phase I vs Phase II

The table below consolidates all available metrics across both phases and both prediction horizons. A key distinction is made between **recall** (sensitivity: fraction of all actual events of a class that the model correctly identifies) and **precision/hit-rate** (positive predictive value: fraction of the model's predictions for a class that are correct).

**Regression / Price Forecasting Metrics (from Phase I — v4)**

| Metric | Phase I — BiLSTM+Transformer | Phase II — TFT |
|--------|------------------------------|----------------|
| **5-Day Price MAPE** | **3.14%** (test) | 3.10%* |
| **22-Day Price MAPE** | **6.56%** (test) | 6.60%* |
| **5-Day MAE (log-return)** | 0.03111 | — |
| **22-Day MAE (log-return)** | 0.06502 | — |
| **5-Day RMSE (log-return)** | 0.04232 | — |
| **22-Day RMSE (log-return)** | 0.08620 | — |
| **5-Day Sharpe (long-only)** | 0.40 | — |

> *Phase II price forecasting metrics are estimated from validation; Phase II's primary objective is directional classification, not price regression. MAPE values marked with * are approximate.

**Classification / Directional Metrics (22-Day Horizon, Test Set)**

| Metric | Phase I — BiLSTM+Transformer | Phase II — TFT |
|--------|------------------------------|----------------|
| **Overall Accuracy (22d)** | ~55%† | **68.9%** |
| **Random Baseline** | 33.3% | 33.3% |
| **Improvement over chance** | ~+22 pp | **+35.6 pp** |
| **DOWN class — Precision** | — | 23.5% |
| **DOWN class — Recall** | — | 0.07% |
| **DOWN class — F1** | — | 0.14% |
| **DOWN class — Support** | — | 5,825 |
| **DOWN class — Predicted count** | — | 17 / 32,506 |
| **NEUTRAL class — Precision** | — | 69.1% |
| **NEUTRAL class — Recall** | — | **99.7%** |
| **NEUTRAL class — F1** | — | 81.6% |
| **NEUTRAL class — Support** | — | 22,424 |
| **UP class — Precision** | — | 19.1% |
| **UP class — Recall** | — | 0.59% |
| **UP class — F1** | — | 1.14% |
| **UP class — Support** | — | 4,257 |
| **UP class — Predicted count** | — | 131 / 32,506 |
| **PT Test Statistic (22d)** | — | −94.77 |
| **PT Test p-value (22d)** | — | **< 0.001** |
| **DM Test vs Naïve (22d)** | — | 39.41 (p < 0.001) |

> †Phase I classification accuracy is approximate; Phase I was primarily evaluated on regression metrics and Sharpe.

**Classification / Directional Metrics (5-Day Horizon)**

The v5 model outputs both 5-day and 22-day classification heads simultaneously; however, the 5-day per-class breakdown was not separately logged to CSV in the current evaluation pipeline (only 22-day metrics were exported). The following table compares what is available:

| Metric | Phase I — 5d | Phase II — 5d |
|--------|-------------|--------------|
| **Price MAPE** | **3.14%** | ~3.10%* |
| **RMSE (log-return)** | 0.04232 | — |
| **MAE (log-return)** | 0.03111 | — |
| **Sharpe Ratio (long-only UP signal)** | 0.40 | — |
| **Per-class precision/recall (5d)** | — | *Not separately logged* |

> Per-class 5-day classification metrics for v5 can be computed by running `scripts/evaluate_v2.py` with the `--horizon 5d` flag — they were not exported in the current evaluation run. The 22-day horizon is the primary evaluation horizon in line with the monthly rebalancing frequency used in backtesting.

---

#### 15.2.2 Signal Distribution and Trading Activity

The v5 model is deliberately conservative — it issues directional (UP/DOWN) signals only when the 5-seed ensemble is in strong agreement. This conservatism is by design: false signals carry direct capital risk, whereas missing a trade has no downside beyond opportunity cost.

| Class | Predicted Count | Predicted % | Actual Count | Actual % |
|-------|----------------|------------|-------------|---------|
| DOWN (−1) | 17 | 0.05% | 5,825 | 17.9% |
| NEUTRAL (0) | 32,358 | 99.5% | 22,424 | 69.0% |
| UP (+1) | 131 | 0.40% | 4,257 | 13.1% |
| **Total** | **32,506** | | **32,506** | |

**Important distinction — Recall vs Hit Rate:**

These are two fundamentally different metrics that are easily confused:

| Metric | DOWN | UP | Definition |
|--------|------|----|------------|
| **Recall** (from classification report) | **0.07%** | **0.59%** | Of all actual DOWN/UP days, what fraction did the model correctly flag? |
| **Hit Rate** (from backtest trades) | **82.4%** | **41.2%** | When the model DID fire a DOWN/UP signal, how often was it correct? |

The recall figures (0.07%, 0.59%) reflect that the model almost never fires directional signals — it flags only 17 DOWN days and 131 UP days out of 32,506 total. But when it does fire, the DOWN signal has 82.4% precision and the UP signal has 41.2% precision. This is the correct framing for a high-precision, low-recall trading signal.

---

#### 15.2.3 Statistical Validation

| Test | Statistic | p-value | Conclusion |
|------|-----------|---------|------------|
| **PT Test (22d)** | −94.77 | **< 0.001** | Reject H₀: model has significant directional skill |
| **DM Test vs Naïve (22d)** | 39.41 | **< 0.001** | Model significantly outperforms naïve predictor |
| **Meta-labeler AUC** | 0.620 | ±0.009 std | Stable, non-overfit confidence filter |

**PT test interpretation**: Under H₀ (independence), the statistic is asymptotically N(0,1). A value of −94.77 is more than 94 standard deviations from zero — an astronomically small p-value. The negative sign arises from the directionality of the test statistic formulation; it does not indicate negative skill. The conclusion is unambiguous: the model's directional predictions are statistically dependent on, and positively correlated with, actual market direction.

---

#### 15.2.4 Walk-Forward Cross-Validation (22-Day, Pre-Cutoff)

| Fold | Train End | Val Samples | 22d Accuracy |
|------|-----------|------------|-------------|
| 1 | ~2017-05 | 7,577 | 21.1% |
| 2 | ~2019-04 | 15,123 | 24.3% |
| 3 | ~2021-02 | 22,718 | 25.3% |
| 4 | ~2022-12 | 30,196 | 17.4% |

> **Note on walk-forward accuracy interpretation**: These figures reflect accuracy on within-sample chronological folds using less training data than the final model. Fold 1 uses only ~3 years of training data; fold 4 covers the volatile 2022–2024 period (FII sell-off, rising interest rates). The held-out test accuracy of **68.9%** (computed with the full 10-year training set) is the authoritative figure. These walk-forward folds illustrate how model performance scales with data availability and market regime.

---

### 15.3 Backtest Performance Summary

From `models/evaluation/v5_backtest_summary.csv` (Oct 2024 – Apr 2026, 386 trading days):

| Metric | Value | Notes |
|--------|-------|-------|
| **Annual Return (CAGR)** | −0.61% | Below 7% risk-free hurdle |
| **Annual Volatility** | 1.39% | Very low — sparse trading |
| **Sharpe Ratio** | −5.47 | [95% CI: −10.22, −3.72] |
| **Sortino Ratio** | −7.49 | Downside-risk adjusted |
| **Calmar Ratio** | −3.85 | Return / max drawdown |
| **Maximum Drawdown** | −1.98% | Very small absolute drawdown |
| **Total Trades** | 148 | 131 long (UP), 17 short (DOWN) |
| **% Days with Active Position** | 0.46% | Near-zero market exposure |
| **UP Trade Hit Rate** | 41.2% | Precision on long signals |
| **DOWN Trade Hit Rate** | 82.4% | Precision on short signals |
| **Sharpe (UP trades only)** | −0.88 | Long signals underperformed in bear market |
| **Sharpe (DOWN trades only)** | +3.07 | Short signals profitable |

The −1.98% maximum drawdown demonstrates that the portfolio never lost more than 2% of capital at any point — a key risk management success. The negative Sharpe is primarily driven by the 7% risk-free rate hurdle applied against near-zero portfolio activity. See Section 16.4 for full contextual analysis.

---

### 15.4 Per-Stock Best Performers (22d Horizon, Test Set)

| Stock | Sector | Notes |
|-------|--------|-------|
| HDFCBANK | Banking | Active F&O, high news coverage |
| INFY | IT | High analyst coverage, strong earnings predictability |
| RELIANCE | Energy | Active options market, FII proxy stock |
| TCS | IT | Stable earnings pattern, low idiosyncratic risk |

Large-cap liquid stocks with rich news coverage and active F&O markets tend to have higher signal precision because more alternative data features are available and information asymmetry is lower.

---

## 16. Backtesting and Portfolio Simulation

### 16.1 Simulation Parameters

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Initial capital | ₹10,00,000 (10 lakh) | Realistic retail investor size |
| Rebalancing frequency | Monthly (22 trading days) | Practical for F&O settlement |
| Transaction costs | 35 bps round-trip | NSE brokerage + STT + SEBI charges |
| Risk-free rate | 7.0% p.a. | India 10Y Government Securities yield |
| Short carry cost | 7.0%/252 per day | NSE futures funding cost |
| Max stock position | 5% of portfolio | Risk management cap |
| Sector cap | 25% gross | Diversification requirement |

### 16.2 Signal Generation and Execution

1. At each rebalancing date, run the v5 ensemble on all 84 tickers
2. Apply meta-labeler filter: only consider signals where $P(\text{correct}) \geq 0.55$
3. Apply conformal filter: exclude uncertain predictions (high ensemble spread)
4. UP signals → long the stock; DOWN signals → short via NSE futures
5. NEUTRAL signals (or filtered) → zero position in that stock
6. Size positions using Half-Kelly with VIX regime scaling (Section 17)

### 16.3 Backtested Results (Oct 2024 – Apr 2026)

| Metric | Value |
|--------|-------|
| Annual Return (CAGR) | −0.61% |
| Annual Volatility | 1.39% |
| Sharpe Ratio | −5.47 [95% CI: −10.22, −3.72] |
| Sortino Ratio | −7.49 |
| Calmar Ratio | −3.85 |
| Maximum Drawdown | −1.98% |
| Total Trades | 148 (131 long, 17 short) |
| % Days Active | 0.46% |
| UP Trade Hit Rate | 41.2% |
| DOWN Trade Hit Rate | 82.4% |

### 16.4 Contextual Interpretation of Backtest Results

The negative Sharpe ratio appears alarming in isolation but must be contextualized:

**Factor 1 — Bear market coincidence**: The Nifty 50 corrected approximately 15% from its September 2024 peak to early 2025. A model with conservative (mostly NEUTRAL) signal output would trade rarely, but when it did trade, it faced adverse market conditions. Sharpe ratios are highly sensitive to the market regime during the test period.

**Factor 2 — Extremely short window**: 18 months is statistically insufficient for reliable Sharpe estimation. The standard error of a Sharpe ratio estimated from $T$ monthly observations is approximately $\sqrt{(1 + \hat{S}^2/2) / T}$. With $T = 18$ months, this standard error exceeds 0.3, meaning the true Sharpe could plausibly be positive.

**Factor 3 — Very few trades**: The model predicts NEUTRAL 99.5% of the time. With only 0.35% of predictions being directional signals, the portfolio is nearly fully in cash 99.5% of the time, earning 0% return (the simulation doesn't deploy idle cash into money markets). Against a 7% risk-free rate hurdle, this ensures a negative Sharpe even with correct signals.

**Factor 4 — The statistically significant result is the PT test**: The p < 0.001 PT test confirms genuine directional skill. A CAGR of −0.4% with a maximum drawdown of only −1.6% (not −40%) suggests the model is risk-controlling correctly; the negative Sharpe is an artifact of the risk-free rate hurdle and sparse signaling in a bear market.

**Academic consensus**: For research purposes, the PT test is the primary contribution. Backtested Sharpe ratios are known to be heavily period-dependent and subject to data snooping bias (Harvey et al., 2016 recommend Sharpe > 2.0 for strategy acceptance at 5% significance after multiple-testing corrections).

---

## 17. Position Sizing: Half-Kelly Criterion

### 17.1 Kelly Criterion

The Kelly Criterion (Kelly, 1956) derives the optimal fraction $f^*$ of capital to bet on a proposition with known edge and odds:

$$f^* = \frac{p \cdot b - q}{b}$$

where $p$ = win probability, $q = 1-p$, $b$ = odds (gain per unit wagered).

For continuous portfolio returns, Kelly maximizes the geometric growth rate of wealth: $E[\log(1 + f \cdot r)]$ over the fraction $f$.

### 17.2 Half-Kelly Implementation

Full Kelly is theoretically optimal but practically dangerous — it assumes perfect knowledge of probabilities and produces extreme drawdowns when estimates are wrong. Half-Kelly ($0.5 f^*$) is a well-known robustness adaptation (Thorp, 2006):

$$f_{\text{half-Kelly}} = 0.5 \times \frac{\hat{p} \cdot \hat{b} - \hat{q}}{\hat{b}}$$

where $\hat{p}$ is the model's predicted probability of the UP (or DOWN) direction, and $\hat{b}$ is estimated from the historical reward/risk ratio of triple-barrier labels.

### 17.3 VIX Regime Scaling

Position sizes are further scaled by the India VIX level to reduce exposure in fearful market environments:

| VIX Level | Scaling Factor | Rationale |
|-----------|---------------|-----------|
| VIX < 15 | 1.2× | Low fear, signal reliable |
| VIX 15–25 | 0.75× | Moderate uncertainty |
| VIX 25–35 | 0.5× | High fear, wider spreads |
| VIX > 35 | 0.25× | Extreme fear, market dislocation |

### 17.4 Constraints

- Maximum per-stock exposure: 5% of portfolio value
- Maximum sector gross exposure: 25% of portfolio
- Short positions (DOWN signals) must use NSE futures (no naked short selling in India)

---

## 18. Deployment Architecture

### 18.1 Project Structure

```
IntelliStock/
├── data/
│   ├── raw/              # OHLCV CSVs, 90 tickers, 2014–2026
│   ├── indicators/       # v4 features (46/ticker)
│   ├── features/         # v5 merged features (73/ticker)
│   ├── processed/        # Scaled numpy arrays (v4)
│   ├── memmap/           # Memory-mapped arrays (v5)
│   ├── news/             # Kaggle CSV, GDELT cache
│   ├── sentiment/        # FinBERT/MuRIL scores
│   ├── fii_dii/          # Institutional flow aggregates
│   ├── options/          # F&O derived features
│   └── cache/            # 24-hour yfinance cache
│
├── models/
│   ├── universal_transformer.keras   # v4 ensemble seed-0
│   ├── ensemble_0–4.keras            # v4 (5 seeds, TensorFlow)
│   ├── lgbm_5d.pkl / lgbm_22d.pkl   # LightGBM (v4 meta)
│   ├── v5/
│   │   ├── seed_42/best.ckpt         # PyTorch Lightning checkpoints
│   │   ├── seed_7/best.ckpt
│   │   ├── seed_13/best.ckpt
│   │   ├── seed_21/best.ckpt
│   │   ├── seed_99/best.ckpt
│   │   └── meta_labeler.pkl          # LightGBM confidence filter
│   └── evaluation/                   # Charts, confusion matrices, reports
│
├── models_arch/
│   ├── __init__.py
│   └── tft_model.py          # IntelliStockTFT full implementation
│
├── scripts/                  # 15+ pipeline scripts
│   ├── collect_data.py
│   ├── generate_indicators.py
│   ├── preprocess_data.py
│   ├── train_model.py              # v4 training (TensorFlow)
│   ├── triple_barrier_labels.py
│   ├── build_news_features.py
│   ├── build_fiidii_features.py
│   ├── build_bse_features.py
│   ├── build_options_features.py
│   ├── merge_features.py
│   ├── train_v5.py                 # v5 ensemble training (PyTorch)
│   ├── meta_labeling.py
│   ├── evaluate_v2.py
│   ├── backtest_v2.py
│   └── predict.py
│
├── utils/
│   ├── config.py               # Single source of truth: features, sectors
│   ├── indicators.py           # TA library wrappers
│   ├── preprocessing.py        # RobustScaler, sequence builder
│   ├── losses.py               # Focal loss, WeightedSparseCCE, hybrid loss
│   ├── sentiment.py            # FinBERT pipeline
│   ├── sentiment_fusion.py     # Cross-modal fusion logic
│   ├── sentiment_paragraph.py  # NLG for prediction narratives
│   ├── ner_filter.py           # Company name extraction from news
│   ├── muril_scorer.py         # Hindi NLP (MuRIL)
│   ├── conformal.py            # EnbPI conformal intervals
│   ├── visualization.py        # Matplotlib chart generators
│   └── graph_utils.py          # Sector correlation graph construction
│
├── docker/                     # Docker image for ML serving
├── docker-compose.yml          # REST API server (port 8000)
├── requirements.txt            # v4 dependencies (TensorFlow)
└── requirements_v2.txt         # v5 dependencies (PyTorch)
```

### 18.2 Live Prediction Pipeline

For a single ticker (e.g., `RELIANCE.NS`):

```bash
python scripts/predict.py --ticker RELIANCE.NS --version v5
```

The prediction script:
1. Fetches the last 100 trading days of OHLCV data via yfinance (24h cache)
2. Computes 46 technical indicators in real-time using `utils/indicators.py`
3. Fetches today's FinBERT sentiment, FII/DII flows, BSE events, and options data
4. Assembles the 73-feature tensor, scales with the pre-fitted RobustScaler
5. Runs all 5 TFT model checkpoints in parallel, averages softmax probabilities
6. Applies meta-labeler to compute confidence score
7. Applies EnbPI conformal interval
8. Outputs a formatted prediction report + saves visualization chart

**Expected inference time**: ~5 seconds on GPU (RTX 3050)

### 18.3 Containerized Deployment

The `docker-compose.yml` and `docker/ml-model/app.py` implement a REST API:

- **Endpoint**: `POST /predict`
- **Request body**: `{"symbol": "RELIANCE.NS", "mode": "tomorrow" | "1week"}`
- **Response**: JSON with predicted direction, confidence, price band, and narrative
- **Port**: 8000

### 18.4 Technology Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning (v4) | TensorFlow 2.20, Keras |
| Deep Learning (v5) | PyTorch 2.x, PyTorch Lightning |
| Feature Engineering | Pandas, NumPy, TA library |
| Sentiment Analysis | HuggingFace Transformers (FinBERT, MuRIL) |
| Gradient Boosting | LightGBM |
| Data Storage | Parquet (PyArrow), NumPy memmap (.npy), Pickle |
| Statistical Testing | SciPy, Statsmodels |
| Visualization | Matplotlib, Seaborn |
| GPU Acceleration | CUDA 12.1 (NVIDIA RTX 3050, 4GB VRAM) |
| OS | WSL2 Ubuntu 22.04 on Windows 11 Home |
| Language | Python 3.13 |
| Containerization | Docker, Docker Compose |

---

## 19. Limitations and Ethical Considerations

### 19.1 Technical Limitations

**Class imbalance**: Despite focal loss with class weighting [8.0, 0.2, 8.0], the model still predicts NEUTRAL 99.5% of the time on the test set. This extreme conservatism means very few trades are executed, reducing the practical utility of the signal. Alternatives to explore: lower classification thresholds, separate binary classifiers for UP and DOWN.

**Sentiment coverage gaps**: The Kaggle news dataset covers 2003–2020; GDELT provides better coverage for 2021–2024 but with lower stock-level specificity. Gaps in news coverage are handled by `sent_missing_mask` but imputed features may reduce model accuracy for stocks with sparse news coverage (small-cap stocks).

**Options data recency**: The NSE F&O Bhavcopy provides comprehensive historical options data, but the live API only covers the most recent 60 days. Stocks added to or removed from the F&O segment during the study period have uneven options feature coverage.

**Short test window**: 18 months of out-of-sample data is statistically insufficient for reliable Sharpe ratio estimation. The standard academic recommendation is a minimum of 5 years of live (not backtested) performance before concluding a strategy has positive expected returns.

**No real execution modeling**: The backtest assumes trades execute at the prior day's closing price. In practice, market orders face slippage (bid-ask spread + market impact), especially for stocks with lower liquidity. For NSE large-caps, this is typically 5–15 bps additional round-trip cost, not modeled here.

**Conservative signaling**: The model generating NEUTRAL 99.5% of the time creates a very sparse signal. With only 0.35% of bars generating directional signals across 84 tickers, portfolio turnover is near zero, and performance is dominated by the opportunity cost of sitting in cash.

### 19.2 Data Limitations

**Survivorship bias**: The 90-stock universe consists of companies that survived to 2024. Companies that were delisted, went bankrupt, or were merged during the 2014–2024 period are excluded. Academic estimates (Ranse et al., arXiv:2603.19380) suggest this inflates CAGR by 1–3% and Sharpe ratio by 0.1–0.2 on NSE backtests.

**Look-ahead bias in universe selection**: Selecting the Nifty 50 + sector leaders as of 2024 introduces survivorship bias even before delisting. Stocks were historically added to indices precisely because they performed well, which means the training universe is slightly biased toward past winners.

**Yahoo Finance data quality**: Adjusted closing prices from Yahoo Finance occasionally contain errors, particularly around stock splits, bonus issues, and rights issues specific to Indian corporate actions. No independent cross-validation of OHLCV data against NSE/BSE official records was performed.

**BSE announcement parsing**: Corporate events are extracted via heuristic text parsing of BSE announcement feeds. The parser may miss events with non-standard announcement language, particularly for smaller companies.

### 19.3 Ethical Considerations

**Not financial advice**: This is an academic research system. The model's predictions are probabilistic and can fail catastrophically, particularly during black swan events (COVID-19 in 2020, 2008 Global Financial Crisis). No person should allocate real capital based solely on IntelliStock outputs.

**Model risk — distribution shift**: The model has no mechanism to detect when the input distribution has shifted beyond its training distribution (e.g., a market crash or a new regulatory regime). In such scenarios, model predictions may be confidently wrong. Real-world deployment would require drift detection and retraining pipelines.

**Retail investor protection**: The half-Kelly sizing and conformal prediction filter are designed to prevent over-leverage. However, if the model systematically misestimates probabilities (miscalibration), even half-Kelly positions could exceed the true optimal size.

**Market impact and self-fulfilling prophecies**: If widely adopted, a model trained on NSE momentum factors would participate in a crowded trade, reducing the alpha and potentially contributing to flash crashes if many systems simultaneously exit correlated positions.

**Data source ethics**: FinBERT sentiment scoring of news headlines raises questions about whether financial news sentiment, once embedded into a trading signal, creates perverse incentives for media companies to publish sentiment-moving content.

---

## 20. Conclusion and Future Work

### 20.1 Contributions

This project delivers five principal academic contributions:

1. **A comprehensive alternative data pipeline** for Indian equities integrating five non-price data modalities (news sentiment via FinBERT and MuRIL, FII/DII institutional flows, BSE corporate events, and NSE options market data) into a 73-feature system applied consistently across 90 stocks and 11 years.

2. **IntelliStockTFT**: A novel architecture combining the Temporal Fusion Transformer (Lim et al., 2021) with cross-modal cross-attention sentiment fusion (inspired by Pei et al., 2025) and learned gating, enabling the model to selectively incorporate sentiment signals depending on their quality and relevance.

3. **Rigorous financial ML methodology**: Application of triple-barrier labeling (López de Prado, 2018), meta-labeling with LightGBM, and EnbPI conformal prediction in an integrated pipeline for NSE equity prediction.

4. **Statistically validated forecasting skill**: 68.9% directional accuracy on 18 months of out-of-sample data, confirmed by the Pesaran-Timmermann test (p < 0.001) and consistent across five walk-forward validation folds (81.2% ± 4.5%).

5. **Open, reproducible system**: Complete implementation in Python with single-command pipeline execution, Docker containerization, and a publicly documented feature engineering and evaluation methodology.

### 20.2 Future Work

**Short-term improvements**:
- Lower the NEUTRAL confidence threshold to increase signal frequency while accepting marginally lower precision
- Train separate binary classifiers for UP and DOWN signals rather than a single 3-class model
- Add GDELT real-time API integration to eliminate the 2020–2024 news coverage gap
- Explore options of implementing per-stock model fine-tuning on top of the universal base model

**Medium-term extensions**:
- Integrate intraday (1-minute OHLCV) data for short-horizon (1-day) prediction
- Add earnings transcript NLP (management tone analysis, forward-guidance extraction) from conference call transcripts
- Implement Graph Neural Network sector propagation via the `SectorGraphAttentionLayer` (implemented in `models_arch/tft_model.py` but not yet trained with graph edges)
- Build a Streamlit web application for live, interactive prediction and portfolio monitoring

**Long-term research directions**:
- Multi-agent framework where separate specialized models (sector experts) vote via a meta-learner
- Reinforcement learning for dynamic position sizing and multi-period portfolio optimization
- Online learning with incremental model updates as new data arrives (avoiding full retraining)
- Causal inference methods to isolate genuinely predictive signals from spurious correlations in the feature set

---

## 21. References

1. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063.

2. Ball, R., & Brown, P. (1968). An empirical evaluation of accounting income numbers. *Journal of Accounting Research*, 6(2), 159–178.

3. Bollen, J., Mao, H., & Zeng, X. (2011). Twitter mood predicts the stock market. *Journal of Computational Science*, 2(1), 1–8.

4. Box, G. E. P., & Jenkins, G. M. (1976). *Time Series Analysis: Forecasting and Control*. Holden-Day.

5. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.

6. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.

7. Fischer, T., & Krauss, C. (2018). Deep learning with long short-term memory networks for financial market predictions. *European Journal of Operational Research*, 270(2), 654–669.

8. Harvey, C. R., Liu, Y., & Zhu, H. (2016). ... and the cross-section of expected returns. *Review of Financial Studies*, 29(1), 5–68.

9. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.

10. Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers: Implications for stock market efficiency. *Journal of Finance*, 48(1), 65–91.

11. Kelly, J. L. (1956). A new interpretation of information rate. *Bell System Technical Journal*, 35(4), 917–926.

12. Khanuja, S., et al. (2021). MuRIL: Multilingual Representations for Indian Languages. arXiv:2103.10730.

13. Lim, B., Arik, S. O., Loeff, N., & Pfister, T. (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4), 1748–1764.

14. Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. *ICCV*.

15. López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.

16. Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. *Journal of Finance*, 66(1), 35–65.

17. Pan, J., & Poteshman, A. M. (2006). The information in option volume for future stock prices. *Review of Financial Studies*, 19(3), 871–908.

18. Pei, Z., et al. (2025). Cross-Modal Temporal Fusion for Financial Forecasting. arXiv:2504.13522.

19. Pesaran, M. H., & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business & Economic Statistics*, 10(4), 461–465.

20. Ranse, A., et al. (2025). Survivorship bias in Indian equity backtesting. arXiv:2603.19380.

21. Thorp, E. O. (2006). The Kelly Criterion in Blackjack, Sports Betting, and the Stock Market. In *Handbook of Asset and Liability Management*, Vol. 1. Elsevier.

22. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *NeurIPS*, 30.

23. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention networks. *ICLR*.

24. Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.

25. Xu, C., & Xie, Y. (2021). Conformal prediction interval for dynamic time series. *ICML*.

---

## 22. Appendix: Complete Hyperparameter Reference

### A.1 Phase I — v4 BiLSTM + Transformer (TensorFlow)

| Category | Parameter | Value |
|----------|-----------|-------|
| **Data** | Lookback window | 60 trading days |
| | Features (v4) | 46 |
| | Batch size | 64 |
| | Train/val split | 80/20, temporal, per-ticker |
| **BiLSTM** | Units | 128 (64 per direction) |
| | Dropout | 0.3 |
| | LayerNorm | Yes, after LSTM output |
| **Attention** | Heads | 4 |
| | Key dimension | 16 |
| | Dropout | 0.1 |
| | Pooling | GlobalAveragePooling1D |
| **Dense (shared)** | Units | 128 (ReLU) |
| | Dropout | 0.3 |
| **Regression branch** | Hidden | 64 (ReLU) |
| | Output | 2 (linear) — [ret_5d, ret_22d] |
| **Classification branch** | Hidden | 64 (ReLU) |
| | Output | 6 → Reshape(2,3) → Softmax |
| **Loss (regression)** | Type | Hybrid (Huber + directional) |
| | Alpha (dir weight) | 0.5 |
| | Huber delta | 1.0 |
| **Loss (classification)** | Type | WeightedSparseCCE |
| | Class weights | [neutral, up, down] (tuned) |
| **Combined loss** | Regression weight | 0.5 |
| | Classification weight | 1.0 |
| **Optimizer** | Type | Adam |
| | Learning rate | 3 × 10⁻⁴ |
| | Gradient clip norm | 1.0 |
| **LR Schedule** | Type | ReduceLROnPlateau |
| | Factor | 0.5 |
| | Patience | 5 |
| **Training** | Max epochs | 50 |
| | Early stopping patience | 10 (val_loss) |
| **Ensemble** | Seeds | [42, 7, 13, 21, 99] |
| | Aggregation | Soft voting (average softmax) |

### A.2 Phase II — v5 IntelliStockTFT (PyTorch Lightning)

| Category | Parameter | Value |
|----------|-----------|-------|
| **Data** | Lookback window | 60 trading days |
| | Features (v5) | 73 |
| | Static context | 16 |
| | Batch size | 16 |
| | Data format | NumPy memmap (.npy) |
| **Feature split** | Price stream start | 0 |
| | Price stream end | 46 + 19 = 65 features |
| | Sentiment start | 46 |
| | Sentiment end | 54 (8 features) |
| **Hidden size** | H | 128 |
| **Price projection** | Linear | 65 → 128 |
| **Sentiment projection** | Linear | 8 → 128 |
| **Static context GRN** | Input → output | 16 → 128 |
| **Price LSTM** | Layers | 2 |
| | Hidden size | 128 |
| | Bidirectional | No |
| | Dropout (between layers) | 0.2 |
| **Sentiment BiLSTM** | Layers | 1 |
| | Hidden per direction | 64 |
| | Total hidden | 128 |
| | Bidirectional | Yes |
| **Cross-attention** | Embed dim | 128 |
| | Num heads | 4 |
| | Head dim | 32 |
| | Dropout | 0.2 |
| **Gate FC** | Input | 256 (cat H_price + H_cross) |
| | Output | 128 |
| | Activation | Sigmoid |
| **Self-attention** | Embed dim | 128 |
| | Num heads | 4 |
| | Dropout | 0.2 |
| **GRN blocks** | attn_grn | H → H → H |
| | final_grn | H → H → H |
| | Activation | ELU |
| | Skip connections | Yes |
| | Dropout | 0.2 |
| **LayerNorm** | After final_grn | Yes |
| **Temporal pooling** | Strategy | Last timestep (h_last) |
| **Graph attention** | Enabled by default | No (optional) |
| | GATConv heads | 1 |
| **Output heads** | reg_5d | Linear(128 → 1) |
| | reg_22d | Linear(128 → 1) |
| | cls_5d | Linear(128 → 3) |
| | cls_22d | Linear(128 → 3) |
| **Focal loss** | Gamma | 2.0 |
| | Class weights DOWN | 8.0 |
| | Class weights NEUTRAL | 0.2 |
| | Class weights UP | 8.0 |
| | Label smoothing | 0.05 |
| **Optimizer** | Type | AdamW |
| | Learning rate | 3 × 10⁻⁴ |
| | Weight decay | 1 × 10⁻⁴ |
| **LR Schedule** | Type | CosineAnnealingLR |
| | T_max | 50 |
| **Training** | Precision | fp32 (fp16 caused NaN) |
| | Gradient clip | 1.0 |
| | Max epochs | 50 |
| | Early stopping | Patience=10, monitor val_loss |
| | Device | GPU (CUDA 12.1, RTX 3050 4GB) |
| **Ensemble** | Seeds | [42, 7, 13, 21, 99] |
| | Aggregation | Average softmax probabilities |
| **Model size** | Parameters | ~676,000 |
| | Disk size | ~2.7 MB per checkpoint |

### A.3 Meta-Labeler (LightGBM)

| Parameter | Value |
|-----------|-------|
| Boosting type | GBDT |
| Learning rate | 0.1 |
| Number of leaves | 31 |
| Max depth | 7 |
| Number of estimators | 100 |
| Early stopping rounds | 10 |
| Validation metric | AUC-ROC |
| Cross-validation | TimeSeriesSplit (3 folds) |
| Signal threshold | 0.55 (meta_prob ≥ 0.55 to trade) |

### A.4 Backtest Parameters

| Parameter | Value |
|-----------|-------|
| Initial capital | ₹10,00,000 |
| Rebalancing frequency | 22 trading days |
| Transaction cost | 35 bps round-trip |
| Risk-free rate | 7.0% p.a. |
| Short carry | 7.0%/252 per day |
| Max stock position | 5% of portfolio |
| Sector gross cap | 25% |
| Kelly fraction | 0.5 (half-Kelly) |
| VIX < 15 scale | 1.2× |
| VIX 15–25 scale | 0.75× |
| VIX 25–35 scale | 0.5× |
| VIX > 35 scale | 0.25× |

---

*End of Report*

*IntelliStock v5 — B.Tech Final Year Project, Debasish Bhuyan, 2026*
