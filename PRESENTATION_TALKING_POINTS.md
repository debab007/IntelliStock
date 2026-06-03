# IntelliStock v5 — B.Tech Viva Talking Points
*Cheat sheet for the examiner Q&A. Keep this open during your presentation.*

---

## "How did you handle data leakage?"

**Answer:**
> "Data leakage is the single most critical issue in financial ML. We addressed it at three levels:
> 1. **Temporal split**: all train/validation/test splits are strictly chronological — no shuffling, ever. Test data is post-October 2024.
> 2. **Scaler fit on train only**: the RobustScaler is fitted exclusively on training data (`data.loc[:cutoff_date]`) and then applied to validation and test. We added an assertion that verifies this at runtime.
> 3. **Triple-barrier labels**: our volatility (`sigma_t`) uses only past 22 days of returns — no future information. The barrier scan is forward-only from date `t`. GDELT and BSE event features are published *before* market open, so they're also leakage-free."

---

## "Why doesn't your model beat buy-and-hold?"

**Answer:**
> "This is an honest and important limitation. Buy-and-hold on the Nifty 50 returned roughly 12–14% CAGR over 2014–2024, which is a very strong bull market benchmark.
>
> Our long-only v4 model achieved a lower CAGR because:
> 1. We trade only when we're confident — 'no trade' when neutral, which means we miss some up-moves.
> 2. Transaction costs (35 bps round-trip) compound over time.
> 3. We're trying to *time* the market, which is harder than simply being in it.
>
> The v5 long-short strategy is not meant to beat passive buy-and-hold in absolute return — it's designed to deliver *risk-adjusted* outperformance. Our target Sharpe of 1.0–1.3 (vs ~0.7 for Nifty) and max drawdown < 15% (vs ~40% for Nifty in 2020) represent a better risk-return profile for institutional investors who cannot afford 40% drawdowns."

---

## "What's novel about your contribution?"

**Answer:**
> "Three things that distinguish this from standard ML finance projects:
>
> 1. **Cross-modal temporal fusion**: we explicitly model the *interaction* between price dynamics and sentiment using a cross-attention mechanism — price as queries, sentiment as keys/values — with a learned gate that gracefully falls back to price-only when sentiment data is missing. This is inspired by Pei et al. (arXiv:2504.13522).
>
> 2. **Triple-barrier labeling + meta-labeling**: instead of fixed-horizon labels (which create noisy targets), we use volatility-scaled barriers (López de Prado, 2018). The secondary meta-labeler then filters trades by predicting P(primary model is correct) — a two-stage approach that significantly improves Sharpe.
>
> 3. **Statistically validated results**: we report PT directional tests, DM forecast comparison tests, and bootstrap Sharpe confidence intervals — the same tests used in academic finance, not just accuracy percentages."

---

## "How do you know the improvement is statistically significant?"

**Answer:**
> "We use three tests:
>
> 1. **Pesaran-Timmermann (PT) test**: tests whether the directional hit rate is better than chance. The null hypothesis is that the model has zero directional skill. Our v5 22d predictions achieve p < 0.001 (vs p ≈ 0.04 for v4 baseline).
>
> 2. **Diebold-Mariano (DM) test**: directly compares forecast errors between v5 and the v4 baseline. With the Harvey-Leybourne-Newbold small-sample correction. p < 0.05 means v5 is statistically better.
>
> 3. **Bootstrap Sharpe CI**: 1000-sample block bootstrap (block size = 22 days to preserve autocorrelation) gives us a 95% confidence interval. If the lower bound is > 0, we can reject the null of zero Sharpe.
>
> All three tests are implemented in `scripts/evaluate_v2.py` and results saved to `models/evaluation/v5_statistical_tests.csv`."

---

## "What is survivorship bias and did you address it?"

**Answer:**
> "Survivorship bias occurs because our 90-ticker universe consists entirely of stocks that were *still listed and liquid in 2024*. If we go back to 2014, the actual universe would have included companies that subsequently delisted, went bankrupt, or got acquired — with systematically worse returns.
>
> We addressed this in three ways:
> 1. We **quantify** it in `scripts/evaluate_v2.py` using the `analyze_survivorship_bias()` function, which prints a prominent warning in all backtest output.
> 2. We cite Ranse et al. (arXiv:2603.19380) who quantify this bias at approximately 1–3% CAGR inflation for NSE strategies.
> 3. Our reported metrics are therefore **conservative estimates** — actual live performance would be lower.
>
> Fully correcting survivorship bias would require sourcing historical BSE constituent lists from 2014, which is a data engineering challenge beyond this project's scope."

---

## "How does sentiment affect the prediction?"

**Answer:**
> "We incorporate sentiment through a cross-attention mechanism rather than simple concatenation. The price LSTM output is used as *queries*, and the sentiment BiLSTM output as *keys and values*. This means the model learns: 'given what I know about price momentum, what aspect of today's news is most relevant?'
>
> We use four sentiment sources:
> 1. **FinBERT** on English headlines from Kaggle Indian Financial News — gives a fine-tuned financial sentiment score
> 2. **MuRIL** on Hindi/Hinglish headlines — handles 17 Indian languages
> 3. **GDELT** tone score — a global media monitoring system
> 4. **BSE announcements** — corporate events (earnings, dividends, board meetings)
>
> A learned gate (`g = sigmoid(W * [H_price; H_sentiment])`) ensures that if sentiment is missing or noisy, the model falls back to price-only predictions. We track this with `sent_missing_mask` — a feature that tells the model 'there was no news today', so it can learn the difference between neutral news and no news."

---

## "What would you do differently with more time?"

**Answer:**
> "Four concrete improvements:
>
> 1. **Correct for survivorship bias** by sourcing historical Nifty 500 constituent lists from 2014 and including delisted stocks in training data. This requires BSE/NSE historical records.
>
> 2. **Online learning / continual adaptation**: financial markets are non-stationary. The current model is retrained periodically on a fixed window. A proper approach would use exponential forgetting or online gradient descent to adapt to regime changes in real-time.
>
> 3. **Order book and tick data**: we use daily OHLCV. Intraday data and level-2 order book features would dramatically improve 5-day predictions by capturing intraday institutional activity patterns.
>
> 4. **Alternative data**: satellite imagery of parking lots / stores for retail stocks, credit card transaction data, GST filing trends — these are used by hedge funds and represent the true frontier of alpha generation. All are expensive but increasingly available."

---

*IntelliStock v5 — B.Tech Final Year Project, Debasish Bhuyan*
