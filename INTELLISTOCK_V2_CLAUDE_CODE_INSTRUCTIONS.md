# INTELLISTOCK 2.0 — COMPLETE REBUILD INSTRUCTIONS FOR CLAUDE CODE
## Feed this entire file to Claude Code (VS Code extension) and say: "Implement everything in this document."

---

> **CONTEXT FOR CLAUDE CODE**
> This document is a complete, self-contained implementation specification for
> upgrading a B.Tech final-year ML project called IntelliStock — a multi-horizon
> NSE stock direction prediction system. The existing codebase (v4) is already
> present in this VS Code workspace. Your job is to implement ALL sections of
> this document in order, without skipping any step. Every section has explicit
> file paths, function signatures, and code logic. Do not deviate from the
> folder structure. Ask for clarification only if a file that should already
> exist is missing. All dependencies must be pip-installable and free/open-source.
> The target runtime environment is Python 3.10+, WSL2 Ubuntu, CUDA available
> via an RTX 3050 (4–6 GB VRAM). Use fp16 mixed precision everywhere possible.

---

## REPOSITORY STRUCTURE TO CREATE / EXTEND

```
intellistock/
├── data/
│   ├── raw/                         # yfinance OHLCV parquets (already exists)
│   ├── news/                        # NEW: raw news corpora
│   │   ├── kaggle_indian_news.csv   # downloaded manually, placed here
│   │   └── gdelt/                   # GDELT per-ticker tone CSVs
│   ├── bse_announcements/           # NEW: BSE corporate filing records
│   ├── fii_dii/                     # NEW: FII/DII daily flow CSVs
│   ├── options/                     # NEW: NSE F&O bhavcopy parquets
│   ├── sentiment/                   # existing FinBERT cache — extend it
│   └── features/                    # NEW: merged feature parquets per ticker
├── models/
│   ├── checkpoints/                 # existing ensemble weights
│   ├── v5/                          # NEW: IntelliStock v5 model weights
│   └── evaluation/                  # existing reports — extend
├── scripts/
│   ├── preprocess_data.py           # existing — do NOT break it
│   ├── train_model.py               # existing — do NOT break it
│   ├── predict.py                   # existing — extend with v5 support
│   ├── build_news_features.py       # NEW
│   ├── build_bse_features.py        # NEW
│   ├── build_options_features.py    # NEW
│   ├── build_fiidii_features.py     # NEW
│   ├── triple_barrier_labels.py     # NEW
│   ├── train_v5.py                  # NEW — full v5 training pipeline
│   ├── meta_labeling.py             # NEW
│   ├── backtest_v2.py               # NEW — long-short + Kelly + regime filter
│   └── evaluate_v2.py               # NEW — DM test, PT test, IC, Sharpe CI
├── utils/
│   ├── config.py                    # existing — extend FEATURE_COLS
│   ├── sentiment.py                 # existing — extend with MuRIL
│   ├── sentiment_fusion.py          # existing — keep for v4 compatibility
│   ├── sentiment_paragraph.py       # existing — unchanged
│   ├── muril_scorer.py              # NEW
│   ├── ner_filter.py                # NEW — company NER validation
│   ├── conformal.py                 # NEW — EnbPI conformal prediction
│   └── graph_utils.py               # NEW — sector-correlation graph builder
├── models_arch/
│   ├── bilstm_transformer.py        # existing v4 architecture — unchanged
│   ├── tft_model.py                 # NEW — Temporal Fusion Transformer
│   └── patchtst_model.py            # NEW — PatchTST backbone
├── notebooks/
│   └── ablation_study.ipynb         # NEW — full ablation table notebook
├── requirements_v2.txt              # NEW
└── INTELLISTOCK_V2_CLAUDE_CODE_INSTRUCTIONS.md  # this file
```

---

## STEP 0 — INSTALL ALL DEPENDENCIES

Create `requirements_v2.txt` with exactly this content, then run
`pip install -r requirements_v2.txt --break-system-packages`:

```
# Core ML
torch>=2.2.0
torchvision
torchaudio
pytorch-forecasting>=1.0.0
pytorch-lightning>=2.2.0
scikit-learn>=1.4.0
lightgbm>=4.3.0
xgboost>=2.0.0

# Time-series / finance
ta>=0.11.0
yfinance>=0.2.37
pandas>=2.1.0
numpy>=1.26.0
scipy>=1.12.0
statsmodels>=0.14.0

# NLP / Sentiment
transformers>=4.40.0
tokenizers>=0.19.0
datasets>=2.19.0
sentencepiece>=0.2.0
accelerate>=0.29.0

# Data acquisition
feedparser>=6.0.11
gdeltdoc>=1.5.0
requests>=2.31.0
beautifulsoup4>=4.12.0
bseindiaapi>=3.2.0
nseindiaapi>=2.0.0

# Graph neural networks
torch-geometric>=2.5.0

# Calibration / conformal
mapie>=0.8.0
crepes>=0.5.0

# Utilities
tqdm>=4.66.0
joblib>=1.3.0
pyarrow>=15.0.0
fastparquet>=2024.2.0
python-dotenv>=1.0.0
matplotlib>=3.8.0
seaborn>=0.13.0
plotly>=5.20.0
jupyter>=1.0.0
ipykernel>=6.29.0
mlfinlab>=0.15.1
```

After installing, verify CUDA with:
```python
import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```
If False, stop and fix WSL2 CUDA drivers before proceeding.

---

## STEP 1 — TRIPLE-BARRIER LABELS
### File: `scripts/triple_barrier_labels.py`

**Purpose:** Replace the existing fixed-horizon percentile-threshold labels
(UP/NEUTRAL/DOWN based on P33 of |log_return|) with volatility-scaled
triple-barrier labels as described by López de Prado (2018, Ch. 3).
This is the single most impactful change for improving 5-day accuracy.

**Algorithm:**
For each stock and each event (trading day t):
1. Compute `sigma_t` = 22-day rolling std of daily log-returns, annualized.
2. Set barriers:
   - Upper barrier: `close[t] * exp(+2 * sigma_t * sqrt(h/252))` where h=5 (5-day horizon)
   - Lower barrier: `close[t] * exp(-2 * sigma_t * sqrt(h/252))`
   - Vertical barrier: t + h trading days (timeout)
3. Scan forward day by day. The label is:
   - `1` (UP)   if upper barrier touched first
   - `-1` (DOWN) if lower barrier touched first
   - `0` (NEUTRAL/timeout) if neither touched within h days
4. For the 22-day horizon, repeat with h=22 and barriers at `+/- 1.5 * sigma_t * sqrt(22/252)`.

**Implementation requirements:**
- Input: DataFrame with columns [date, open, high, low, close, volume] per ticker
- Output: DataFrame with columns [date, ticker, label_5d, label_22d, ret_5d, ret_22d,
  sigma_t, upper_5d, lower_5d, upper_22d, lower_22d]
- Use mlfinlab's `get_events` and `get_labels` if available, otherwise implement
  the scan loop manually using vectorized pandas/numpy operations
- Save output to `data/features/{ticker}_labels.parquet`
- Add a function `compare_label_distributions(old_labels, new_labels)` that prints
  class balance statistics side-by-side so we can verify the new labels aren't
  collapsing to a dominant class
- All label computation must use only data available BEFORE date t (no leakage)

**Function signatures to implement:**
```python
def compute_daily_volatility(close: pd.Series, span: int = 22) -> pd.Series:
    """EWM std of log-returns, annualized."""

def get_triple_barrier_labels(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    sigma: pd.Series,
    horizon: int,
    pt_sl: tuple = (2.0, 2.0),   # (profit-take multiplier, stop-loss multiplier)
) -> pd.DataFrame:
    """Returns df with [t1 (vertical barrier date), label, ret]."""

def build_all_labels(
    tickers: list,
    data_dir: str = "data/raw",
    output_dir: str = "data/features",
    cutoff_date: str = "2024-10-01",
) -> None:
    """Main entry point. Processes all tickers, saves parquets."""
```

---

## STEP 2 — FREE NEWS DATA ACQUISITION
### File: `scripts/build_news_features.py`

**Purpose:** Build a 10-year (2014–2024) daily sentiment time-series for each
of the 90 NSE tickers from four free sources, then score every headline with
FinBERT and MuRIL and aggregate to 8 daily features per ticker.

### 2A — Kaggle Indian Financial News (2003–2020)

The dataset `hkapoor/indian-financial-news-articles-20032020` must be
downloaded manually by the user from Kaggle and placed at
`data/news/kaggle_indian_news.csv`. The script must check for this file at
startup and print clear instructions if it's missing:
```
[MISSING] data/news/kaggle_indian_news.csv
Download from: https://www.kaggle.com/datasets/hkapoor/indian-financial-news-articles-20032020
Place the CSV at the path above, then re-run this script.
```

Expected columns: `[headline, date, source, url]` or similar — handle both
`headline` and `title` column names gracefully.

NER matching logic (implement in `utils/ner_filter.py`):
- Load company names and aliases from `utils/config.py` (add a `TICKER_NAMES`
  dict mapping each ticker symbol to a list of name variants, e.g.,
  `"RELIANCE": ["Reliance Industries", "Reliance Jio", "RIL", "Mukesh Ambani"]`)
- For each headline, check if ANY alias of the target ticker appears as a
  whole word (case-insensitive, word-boundary regex). Only keep headline if match.
- This is mandatory — without NER filtering, noise overwhelms signal.

### 2B — GDELT DOC 2.0 API (2017–present)

Use `gdeltdoc` Python library. For each ticker, query with the company's full
name as a phrase and filter by theme `ECON_STOCKMARKET`. Fetch:
- `timelinevolraw` — daily article count
- `timelinetone` — average tone score (-100 to +100, normalize to -1 to +1)

Rate limit: sleep 2 seconds between ticker queries. Cache results to
`data/news/gdelt/{ticker}_tone.csv` and `data/news/gdelt/{ticker}_vol.csv`.
Skip tickers where GDELT returns empty results (this will happen for smaller
names — fail silently, log to `data/news/gdelt/gdelt_coverage.log`).

```python
from gdeltdoc import GdeltDoc, Filters

def fetch_gdelt_tone(ticker: str, company_name: str,
                     start: str, end: str) -> pd.DataFrame:
    """Returns df with [date, gdelt_tone, gdelt_vol]. Handles empty results."""
    gd = GdeltDoc()
    f = Filters(
        keyword=f'"{company_name}"',
        start_date=start,
        end_date=end,
        theme="ECON_STOCKMARKET",
        country="India",
    )
    try:
        tone = gd.timeline_search("timelinetone", f)
        vol  = gd.timeline_search("timelinevolraw", f)
        # merge on date, return
    except Exception as e:
        log(f"GDELT failed for {ticker}: {e}")
        return pd.DataFrame()
```

### 2C — BSE Corporate Announcements

Use `bseindiaapi` library. For each ticker:
1. Look up the BSE scrip code (add `BSE_SCRIP_CODES` dict to `utils/config.py`)
2. Fetch announcements with `BSE.announcements(scripcode=code, from_date=..., to_date=...)`
3. Categories to track: RESULT, BOARD_MEETING, INSIDER, AGM, DIVIDEND, SPLIT, BONUS, UPDATE
4. Save raw records to `data/bse_announcements/{ticker}_announcements.parquet`

Create a function `encode_bse_events(df_ann, trading_dates)` that returns a
DataFrame indexed on trading dates with these one-hot columns:
```
bse_result_announced      # 1 on day results filing appears
bse_board_meeting         # 1 on day of board meeting announcement
bse_insider_trade         # 1 if insider trading disclosure
bse_dividend_or_split     # 1 if dividend/bonus/split declared
bse_agm                   # 1 on AGM announcement
bse_event_count           # total announcements that day (log-scaled)
bse_days_to_result        # trading days until next known results date (from resultCalendar)
bse_days_since_result     # trading days since last results date
```
These 8 features are extremely high-signal and completely free.
Rate limit: 2 requests/second, run after-market hours (add a `--throttle` flag).

### 2D — Aggregate to Daily Sentiment Features

For each (ticker, trading_date), merge all four sources and compute these
**8 daily sentiment features** (these become new input columns for the model):

```python
SENTIMENT_FEATURE_COLS = [
    "sent_finbert_mean",      # relevance-weighted mean FinBERT score, last 1 day
    "sent_finbert_std",       # std of FinBERT scores (controversy proxy)
    "sent_finbert_5d_ema",    # 5-day EMA of sent_finbert_mean
    "sent_muril_mean",        # MuRIL score on Hindi headlines (0 if none)
    "sent_news_volume_z",     # z-scored article count (20-day rolling z-score)
    "sent_gdelt_tone",        # GDELT normalized tone [-1, +1]
    "sent_missing_mask",      # 1 if NO news found for this ticker-day (learn missingness)
    "sent_fls_count",         # count of Forward-Looking-Statement headlines (finbert-fls)
]
```

Missing days: do NOT fill with 0. Set `sent_missing_mask=1` and fill all other
sentiment fields with their 5-day backward-fill. If 5 consecutive days are
missing, fill with the ticker's 60-day rolling mean. This way the model learns
the difference between "no news today" and "neutral news today".

Save final output to `data/features/{ticker}_sentiment.parquet` indexed by date.

---

## STEP 3 — FII/DII INSTITUTIONAL FLOW FEATURES
### File: `scripts/build_fiidii_features.py`

**Purpose:** Add daily FII (Foreign Institutional Investor) and DII (Domestic
Institutional Investor) net buy/sell flows as market-level features. These are
free, official, and highly predictive of near-term market direction.

**Data source:** NSE publishes FII/DII data at:
`https://www.nseindia.com/api/fiidiiTradeReact`
Also available as historical CSV from:
`https://archives.nseindia.com/content/nsccl/fao_participant_oi_{DDMMYYYY}.csv`

Use `nseindiaapi` library's `NSE.fiiDiiTradeReact()` method for recent data.
For historical data (2014–2022), scrape the NSE archives CSV endpoint in a
loop over trading dates. Cache all raw data to `data/fii_dii/raw/`.

Compute these features (market-wide, same value for all tickers on a given day):
```python
FII_DII_FEATURE_COLS = [
    "fii_net_flow",           # FII net buy - sell in crores
    "dii_net_flow",           # DII net buy - sell in crores
    "fii_net_flow_z20",       # 20-day rolling z-score of fii_net_flow
    "dii_net_flow_z20",       # 20-day rolling z-score of dii_net_flow
    "fii_dii_divergence",     # fii_net_flow - dii_net_flow (divergence signal)
    "inst_flow_5d_sum",       # 5-day cumulative FII+DII net flow
]
```

Save to `data/fii_dii/fii_dii_daily.parquet` indexed by date.
Merge into master feature set in `scripts/build_news_features.py`'s final merge step.

---

## STEP 4 — NSE OPTIONS IMPLIED FEATURES
### File: `scripts/build_options_features.py`

**Purpose:** Extract market-implied directional signals from NSE F&O data.
Options markets are forward-looking and carry information not in price history.

**Data source (free):** NSE publishes daily F&O bhavcopy at:
`https://archives.nseindia.com/content/fo/fo_mktlots.csv` (lot sizes)
`https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{YYYYMMDD}_F_0000.csv.zip`

For the most recent data use `nseindiaapi`'s `NSE.optionChain(symbol)`.

Compute per-ticker per-day:
```python
OPTIONS_FEATURE_COLS = [
    "pcr_oi",           # put-call ratio by open interest (near ATM strikes, ±5%)
    "iv_skew",          # IV(ATM put) - IV(ATM call), normalized by ATM IV
    "max_pain",         # max pain price normalized as (max_pain - close) / close
    "pcr_5d_change",    # 5-day change in pcr_oi (momentum of options positioning)
]
```

For stocks with no liquid options (smaller names), fill all 4 fields with 0 and
set a 5th feature `options_available` = 0. For Nifty 50 constituents, this data
is always available.

Save per-ticker to `data/options/{ticker}_options.parquet`.

**Implementation note:** Parsing the F&O bhavcopy zip files requires:
```python
import zipfile, io
resp = requests.get(url)
with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
    df = pd.read_csv(z.open(z.namelist()[0]))
```
Handle HTTP 403/404 (some dates missing) with try/except and skip.

---

## STEP 5 — MURIL HINDI SENTIMENT SCORER
### File: `utils/muril_scorer.py`

**Purpose:** Score Hindi and code-switched (Hinglish) financial headlines using
Google's MuRIL model, which handles 17 Indian languages including transliteration.

```python
# utils/muril_scorer.py

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np

MURIL_MODEL_ID = "google/muril-base-cased"

# We fine-tune MuRIL on a small Hindi financial sentiment dataset.
# The fine-tuned checkpoint is saved at models/muril_finetuned/.
# If the fine-tuned checkpoint does not exist, fall back to zero-shot
# using a simple positive/negative word lexicon for Hindi financial terms.

HINDI_POSITIVE_WORDS = [
    "मुनाफा", "लाभ", "वृद्धि", "तेजी", "बढ़त", "उछाल", "रिकॉर्ड",
    "profit", "gain", "growth", "rally", "surge", "record", "strong",
]
HINDI_NEGATIVE_WORDS = [
    "नुकसान", "गिरावट", "मंदी", "घाटा", "कमजोर", "गिरा", "डूबा",
    "loss", "fall", "decline", "weak", "crash", "drop", "slump",
]

class MuRILScorer:
    def __init__(self, model_path: str = "models/muril_finetuned"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_model(model_path)

    def _load_model(self, model_path):
        """Load fine-tuned checkpoint if available, else base MuRIL."""
        import os
        if os.path.exists(model_path):
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_path).to(self.device)
            self.use_model = True
        else:
            print("[MuRIL] Fine-tuned checkpoint not found. Using lexicon fallback.")
            self.use_model = False

    def score(self, texts: list[str]) -> list[float]:
        """Returns list of scores in [-1, +1]. Positive = bullish."""
        if self.use_model:
            return self._score_with_model(texts)
        return self._score_with_lexicon(texts)

    def _score_with_model(self, texts):
        self.model.eval()
        scores = []
        batch_size = 16
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                enc = self.tokenizer(batch, return_tensors="pt",
                                     truncation=True, max_length=128,
                                     padding=True).to(self.device)
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                # Assume label 0=negative, 1=neutral, 2=positive
                batch_scores = (probs[:, 2] - probs[:, 0]).tolist()
                scores.extend(batch_scores)
        return scores

    def _score_with_lexicon(self, texts):
        scores = []
        for text in texts:
            tl = text.lower()
            pos = sum(1 for w in HINDI_POSITIVE_WORDS if w in tl)
            neg = sum(1 for w in HINDI_NEGATIVE_WORDS if w in tl)
            total = pos + neg
            scores.append((pos - neg) / total if total > 0 else 0.0)
        return scores


def finetune_muril_on_hindi_news(
    train_csv: str,        # CSV with columns [text, label] where label in {0,1,2}
    output_dir: str = "models/muril_finetuned",
    epochs: int = 3,
    batch_size: int = 8,   # small batch for 4-6 GB VRAM
    lr: float = 2e-5,
):
    """
    Fine-tune MuRIL on Hindi financial sentiment data.
    Use gradient_checkpointing=True and fp16=True for RTX 3050 compatibility.
    train_csv: use kdave/Indian_Financial_News from HuggingFace or a custom
               manually labeled Hindi-headline CSV (even 500 examples helps).

    To get training data:
    from datasets import load_dataset
    ds = load_dataset("kdave/Indian_Financial_News")
    # This has English Indian financial news; relabel as needed for Hindi.
    # Alternatively, manually label 200-500 Hindi headlines using Gemini/Claude
    # and save as CSV. The function will fine-tune on whatever you provide.
    """
    from transformers import (TrainingArguments, Trainer,
                               AutoModelForSequenceClassification,
                               AutoTokenizer, DataCollatorWithPadding)
    from datasets import Dataset
    import pandas as pd

    df = pd.read_csv(train_csv)
    tokenizer = AutoTokenizer.from_pretrained(MURIL_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MURIL_MODEL_ID, num_labels=3)
    model.gradient_checkpointing_enable()

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)

    ds = Dataset.from_pandas(df[["text", "label"]])
    ds = ds.map(tokenize, batched=True)

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        fp16=True,
        save_strategy="epoch",
        logging_steps=20,
        report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      data_collator=DataCollatorWithPadding(tokenizer))
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[MuRIL] Fine-tuned model saved to {output_dir}")
```

---

## STEP 6 — MASTER FEATURE MERGE
### Extend: `utils/config.py`

Add the following to `utils/config.py`. Do NOT remove any existing content.

```python
# ── IntelliStock v5 feature configuration ──────────────────────────────────

# Sentiment features (8) — new for v5
SENTIMENT_FEATURE_COLS = [
    "sent_finbert_mean",
    "sent_finbert_std",
    "sent_finbert_5d_ema",
    "sent_muril_mean",
    "sent_news_volume_z",
    "sent_gdelt_tone",
    "sent_missing_mask",
    "sent_fls_count",
]

# BSE corporate event features (8) — new for v5
BSE_EVENT_FEATURE_COLS = [
    "bse_result_announced",
    "bse_board_meeting",
    "bse_insider_trade",
    "bse_dividend_or_split",
    "bse_agm",
    "bse_event_count",
    "bse_days_to_result",
    "bse_days_since_result",
]

# FII/DII flow features (6) — new for v5
FII_DII_FEATURE_COLS = [
    "fii_net_flow",
    "dii_net_flow",
    "fii_net_flow_z20",
    "dii_net_flow_z20",
    "fii_dii_divergence",
    "inst_flow_5d_sum",
]

# Options features (5) — new for v5
OPTIONS_FEATURE_COLS = [
    "pcr_oi",
    "iv_skew",
    "max_pain",
    "pcr_5d_change",
    "options_available",
]

# Original 46 features — unchanged from v4
V4_FEATURE_COLS = [
    "Open", "High", "Low", "Close", "Volume",
    "MA_20", "EMA_10", "EMA_20", "EMA_50",
    "RSI", "MACD", "MACD_signal", "MACD_diff",
    "Stoch_K", "Stoch_D", "Williams_R",
    "BB_pct", "ATR_14",
    "Vol_10d", "Vol_Ratio", "Vol_Spike",
    "ADX", "CCI", "OBV", "Volume_MA_ratio",
    "Returns", "Volatility", "Ret_5d", "Ret_22d", "RS_5d", "RS_22d",
    "Nifty_Return", "Nifty_Volatility", "Price_to_MA50", "RSI_MA10",
    "DOW_sin", "DOW_cos", "MOY_sin", "MOY_cos",
    "Z_Score_20", "Excess_Return",
    "IndiaVIX_Level", "IndiaVIX_Change", "IndiaVIX_ZScore",
    "USDINR_Return", "Crude_Return",
]

# v5 total: 46 + 8 + 8 + 6 + 5 = 73 features
V5_FEATURE_COLS = (V4_FEATURE_COLS + SENTIMENT_FEATURE_COLS +
                   BSE_EVENT_FEATURE_COLS + FII_DII_FEATURE_COLS +
                   OPTIONS_FEATURE_COLS)

N_FEATURES_V5 = len(V5_FEATURE_COLS)  # should be 73

# Ticker name aliases for NER filtering (extend as needed)
TICKER_NAMES = {
    "TCS":          ["Tata Consultancy Services", "TCS", "Tata Consultancy"],
    "INFY":         ["Infosys", "INFY", "Infosys Limited"],
    "HCLTECH":      ["HCL Technologies", "HCL Tech", "HCLTECH"],
    "WIPRO":        ["Wipro", "Wipro Limited"],
    "TECHM":        ["Tech Mahindra", "TechM"],
    "LTIM":         ["LTIMindtree", "LTI Mindtree", "LTIM"],
    "HDFCBANK":     ["HDFC Bank", "HDFC Banking", "HDFCBANK"],
    "ICICIBANK":    ["ICICI Bank", "ICICI Banking"],
    "KOTAKBANK":    ["Kotak Mahindra Bank", "Kotak Bank"],
    "BAJFINANCE":   ["Bajaj Finance", "Bajaj Financial"],
    "HINDUNILVR":   ["Hindustan Unilever", "HUL"],
    "ITC":          ["ITC Limited", "ITC Ltd"],
    "NESTLEIND":    ["Nestle India", "Nestlé India"],
    "BRITANNIA":    ["Britannia Industries", "Britannia"],
    "RELIANCE":     ["Reliance Industries", "Reliance", "RIL", "Mukesh Ambani"],
    "ONGC":         ["ONGC", "Oil and Natural Gas", "Oil & Natural Gas"],
    "GAIL":         ["GAIL India", "GAIL Limited"],
    "NTPC":         ["NTPC Limited", "NTPC", "National Thermal Power"],
    "BPCL":         ["Bharat Petroleum", "BPCL"],
    "IOC":          ["Indian Oil", "IOC", "Indian Oil Corporation"],
    "TATAMOTORS":   ["Tata Motors", "Tata Motor"],
    "MARUTI":       ["Maruti Suzuki", "Maruti"],
    "EICHERMOT":    ["Eicher Motors", "Royal Enfield"],
    "BAJAJ-AUTO":   ["Bajaj Auto", "Bajajato"],
    "TATASTEEL":    ["Tata Steel", "Tata Steel Limited"],
    "JSWSTEEL":     ["JSW Steel", "JSW"],
    "HINDALCO":     ["Hindalco", "Hindalco Industries"],
    "COALINDIA":    ["Coal India", "CIL"],
    "SUNPHARMA":    ["Sun Pharmaceutical", "Sun Pharma"],
    "CIPLA":        ["Cipla", "Cipla Limited"],
    "DRREDDY":      ["Dr Reddy", "Dr. Reddy's", "DRL"],
    "LUPIN":        ["Lupin Limited", "Lupin"],
    "BIOCON":       ["Biocon", "Biocon Limited"],
    "BHARTIARTL":   ["Bharti Airtel", "Airtel"],
    "IDEA":         ["Vodafone Idea", "Vi", "Idea Cellular"],
    "ULTRACEMCO":   ["UltraTech Cement", "Ultratech"],
    "GRASIM":       ["Grasim Industries", "Grasim"],
    "LT":           ["Larsen and Toubro", "L&T", "Larsen & Toubro"],
    "IRCTC":        ["IRCTC", "Indian Railway Catering"],
    "DMART":        ["Avenue Supermarts", "DMart", "D-Mart"],
    "BEL":          ["Bharat Electronics", "BEL"],
    "ADANIENT":     ["Adani Enterprises", "Adani Group"],
    "ADANIPORTS":   ["Adani Ports", "APSEZ"],
    "ADANIGREEN":   ["Adani Green Energy", "Adani Green"],
}

# BSE scrip codes (add more as needed; look up missing ones at bseindia.com)
BSE_SCRIP_CODES = {
    "TCS": "532540", "INFY": "500209", "HCLTECH": "532281",
    "WIPRO": "507685", "RELIANCE": "500325", "HDFCBANK": "500180",
    "ICICIBANK": "532174", "KOTAKBANK": "500247", "BAJFINANCE": "500034",
    "HINDUNILVR": "500696", "ITC": "500875", "NESTLEIND": "500790",
    "TATAMOTORS": "500570", "MARUTI": "532500", "TATASTEEL": "500470",
    "JSWSTEEL": "500228", "HINDALCO": "500440", "SUNPHARMA": "524715",
    "CIPLA": "500087", "DRREDDY": "500124", "LUPIN": "500257",
    "BHARTIARTL": "532454", "ULTRACEMCO": "532538", "LT": "500510",
    "ADANIENT": "512599", "ADANIPORTS": "532921", "NTPC": "532555",
    "ONGC": "500312", "BPCL": "500547", "COALINDIA": "533278",
}
```

Now create `scripts/merge_features.py` that:
1. Loads `data/features/{ticker}_labels.parquet` (from Step 1)
2. Loads existing 46-feature sequences from the v4 preprocessing pipeline
3. Loads `data/features/{ticker}_sentiment.parquet` (from Step 2)
4. Loads `data/fii_dii/fii_dii_daily.parquet` (from Step 3)
5. Loads `data/options/{ticker}_options.parquet` (from Step 4)
6. Merges all on (ticker, date) with left join on trading dates
7. Applies RobustScaler fitted on TRAINING data only (pre-2024-10-01) for
   all 73 features. **Fit on train, apply to val and test.**
8. Builds sliding windows of shape `(60, 73)` — same 60-day window, now 73 features
9. Saves to `data/features/{ticker}_v5_sequences.parquet`
10. Logs feature coverage statistics: for each of the 27 new features, what % of
    (ticker, day) pairs have real vs imputed values?

---

## STEP 7 — TEMPORAL FUSION TRANSFORMER MODEL
### File: `models_arch/tft_model.py`

**Purpose:** Implement a Temporal Fusion Transformer (Lim et al., IJF 2021)
adapted for IntelliStock v5 with:
- Static inputs: sector one-hot (10-dim), market-cap bucket (3-dim), beta bucket (3-dim)
- Time-varying known inputs: calendar features (DOW_sin/cos, MOY_sin/cos,
  BSE event flags, days_to_result) — things known in advance
- Time-varying observed inputs: all 73 features minus the "known" ones
- Cross-attention between price stream and sentiment stream
- Dual output heads: regression (log_return_5d, log_return_22d) + classification
  (3-class per horizon)

Use `pytorch-forecasting`'s `TemporalFusionTransformer` class as the backbone.
Wrap it in a custom `IntelliStockTFT` class that:
1. Subclasses `pl.LightningModule`
2. Accepts the 73-feature input tensor of shape `(batch, 60, 73)` and static
   context vector of shape `(batch, 16)` (sector 10 + market-cap 3 + beta 3)
3. Routes features into the TFT's static/time-known/time-observed slots
4. Adds a cross-attention block between the TFT's enriched sequence and the
   8-feature sentiment sub-tensor
5. Produces dual heads (same as v4)

If `pytorch-forecasting`'s TFT is difficult to adapt for the cross-attention
extension, implement a custom lightweight TFT with the following mandatory
components (do not skip any):
- Variable Selection Networks (VSN) for both static and time-varying inputs
- Gated Residual Networks (GRN)
- Temporal self-attention (LSTM encoder + MHA decoder)
- Cross-attention: `H_price` (from LSTM output) as queries,
  `H_sent` (from separate sentiment BiLSTM) as keys+values
- Gating mechanism: learned gate `g = sigmoid(W * [H_price; H_sent])`,
  output `= g * H_cross + (1-g) * H_price` (ensures fallback to price-only)

**Key hyperparameters (start with these):**
```python
TFT_CONFIG = {
    "hidden_size": 128,
    "lstm_layers": 2,
    "dropout": 0.1,
    "attention_head_size": 4,
    "max_encoder_length": 60,
    "learning_rate": 1e-3,
    "batch_size": 32,          # 32 for 4-6 GB VRAM with fp16
    "gradient_clip_val": 0.1,
}
```

---

## STEP 8 — GRAPH ATTENTION LAYER (SECTOR-CORRELATION)
### File: `utils/graph_utils.py` and extension to `models_arch/tft_model.py`

**Purpose:** Model the 90 NSE stocks as nodes in a dynamic graph where edges
represent (a) sector membership and (b) rolling pairwise return correlations.
This allows the model to capture contagion effects (e.g., bad news for HDFCBANK
raises probability of DOWN for ICICIBANK).

### graph_utils.py

```python
import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data

SECTOR_MAP = {
    "TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "WIPRO": "IT",
    "TECHM": "IT", "LTIM": "IT",
    "HDFCBANK": "Banking", "ICICIBANK": "Banking", "KOTAKBANK": "Banking",
    "BAJFINANCE": "Banking",
    "HINDUNILVR": "FMCG", "ITC": "FMCG", "NESTLEIND": "FMCG",
    "BRITANNIA": "FMCG",
    "RELIANCE": "Energy", "ONGC": "Energy", "GAIL": "Energy",
    "NTPC": "Energy", "BPCL": "Energy", "IOC": "Energy",
    "TATAMOTORS": "Auto", "MARUTI": "Auto", "EICHERMOT": "Auto",
    "BAJAJ-AUTO": "Auto",
    "TATASTEEL": "Metals", "JSWSTEEL": "Metals", "HINDALCO": "Metals",
    "COALINDIA": "Metals",
    "SUNPHARMA": "Pharma", "CIPLA": "Pharma", "DRREDDY": "Pharma",
    "LUPIN": "Pharma", "BIOCON": "Pharma",
    "BHARTIARTL": "Telecom", "IDEA": "Telecom",
    "ULTRACEMCO": "Infra", "GRASIM": "Infra", "LT": "Infra",
    "IRCTC": "Infra", "DMART": "Infra",
    "BEL": "Other", "ADANIENT": "Other", "ADANIPORTS": "Other",
    "ADANIGREEN": "Other",
}

def build_sector_edges(tickers: list) -> torch.Tensor:
    """Returns edge_index tensor for same-sector pairs."""
    edges = []
    for i, t1 in enumerate(tickers):
        for j, t2 in enumerate(tickers):
            if i != j and SECTOR_MAP.get(t1) == SECTOR_MAP.get(t2):
                edges.append([i, j])
    return torch.tensor(edges, dtype=torch.long).t().contiguous()

def build_correlation_edges(
    returns_df: pd.DataFrame,  # shape (T, n_tickers), columns = tickers
    tickers: list,
    window: int = 60,
    threshold: float = 0.4,    # only add edge if |corr| > threshold
    date: str = None,
) -> tuple:
    """
    Build dynamic correlation-weighted edges for date `date`.
    Returns (edge_index, edge_weight) for use with GATConv.
    Uses only the 60 trading days BEFORE `date` to avoid leakage.
    """
    if date:
        idx = returns_df.index.get_loc(date)
        window_returns = returns_df.iloc[max(0, idx-window):idx]
    else:
        window_returns = returns_df.tail(window)

    corr = window_returns[tickers].corr().values
    edges, weights = [], []
    n = len(tickers)
    for i in range(n):
        for j in range(n):
            if i != j and abs(corr[i, j]) > threshold:
                edges.append([i, j])
                weights.append(corr[i, j])

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(weights, dtype=torch.float)
    return edge_index, edge_weight
```

Add a `SectorGraphAttentionLayer` to `models_arch/tft_model.py` using
`torch_geometric.nn.GATConv`. After the TFT encoder produces stock-level
embeddings `H` of shape `(n_tickers, d)`, apply one round of graph attention
and add a residual connection: `H_final = H + GAT(H, edge_index, edge_weight)`.

For batch training where all 90 stocks are processed together per day,
use `torch_geometric.data.Batch` to handle the graph. For per-stock sequential
training (where each sample is one stock's 60-day window), skip the graph layer
and add it only during portfolio-level inference.

---

## STEP 9 — META-LABELING
### File: `scripts/meta_labeling.py`

**Purpose:** Train a secondary binary classifier that, given the primary model's
direction prediction AND a feature vector, predicts WHETHER to take the trade.
This dramatically improves Sharpe by filtering low-confidence or regime-adverse trades.

```python
# scripts/meta_labeling.py
"""
Meta-labeling (López de Prado, 2018, Ch. 3).
Primary model: IntelliStock TFT → predicts direction (UP/DOWN/NEUTRAL)
Secondary model: predicts P(primary model is correct) for this specific trade

Training procedure:
1. Run primary model on validation set → get predicted direction
2. Compare to actual triple-barrier label → create binary target:
   meta_label = 1 if primary_prediction == actual_label else 0
3. Train a LightGBM classifier on:
   [primary_confidence, VIX_level, VIX_regime (low/mid/high),
    sentiment_score, sent_momentum, sector_one_hot,
    days_to_earnings, recent_vol_ratio, market_trend_20d]
   → predicts meta_label
4. At inference: only take a trade when meta_model.predict_proba >= 0.55

This gives you "trade / no-trade" decisions layered on top of direction.
"""

META_FEATURES = [
    "primary_confidence",     # max(softmax) from TFT
    "primary_margin",         # 2nd_max - 3rd_max (distinctiveness)
    "india_vix",              # VIX level
    "india_vix_regime",       # 0=low (<13), 1=mid (13-25), 2=high (>25)
    "sent_finbert_mean",
    "sent_momentum",          # sent_finbert_5d_ema minus 22d ema
    "fii_net_flow_z20",
    "vol_ratio",              # Vol_10d / Vol_60d
    "days_to_result",         # from BSE calendar
    "nifty_trend_20d",        # Nifty 20d return (market trend)
] + [f"sector_{s}" for s in ["IT","Banking","FMCG","Energy","Auto",
                               "Metals","Pharma","Telecom","Infra","Other"]]


def train_meta_labeler(
    primary_preds: pd.DataFrame,  # cols: [ticker, date, pred_5d, pred_22d, conf_5d, conf_22d]
    actual_labels: pd.DataFrame,  # cols: [ticker, date, label_5d, label_22d]
    feature_df: pd.DataFrame,     # the 73-feature daily dataframe
    output_path: str = "models/v5/meta_labeler.pkl",
    horizon: str = "22d",
):
    import lightgbm as lgb
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import roc_auc_score
    import joblib

    # Merge and create binary target
    merged = primary_preds.merge(actual_labels, on=["ticker", "date"])
    merged["meta_label"] = (merged[f"pred_{horizon}"] == merged[f"label_{horizon}"]).astype(int)

    # Build meta-feature matrix
    X = build_meta_features(merged, feature_df)
    y = merged["meta_label"]

    # Time-series cross-validation (3 folds, no shuffle)
    tscv = TimeSeriesSplit(n_splits=3)
    aucs = []
    for train_idx, val_idx in tscv.split(X):
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                  num_leaves=31, random_state=42)
        clf.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = clf.predict_proba(X.iloc[val_idx])[:, 1]
        aucs.append(roc_auc_score(y.iloc[val_idx], preds))
    print(f"[MetaLabel] AUC across folds: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")

    # Final fit on all training data
    final_clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=42)
    final_clf.fit(X, y)
    joblib.dump(final_clf, output_path)
    print(f"[MetaLabel] Saved to {output_path}")
    return final_clf
```

---

## STEP 10 — CONFORMAL PREDICTION (ENBI)
### File: `utils/conformal.py`

**Purpose:** Add statistically valid prediction intervals using the Ensemble
Batch Prediction Intervals (EnbPI) method (Xu & Xie, ICML 2021). Use your
existing 5-seed ensemble as the bootstrap base.

```python
# utils/conformal.py
"""
Conformal trade filter:
- For each prediction, compute a conformal confidence interval
- Only trade when the interval does NOT contain 0 (i.e., the direction
  is unambiguous at the chosen significance level)
- This filters out ~30-40% of trades but significantly improves hit rate
  on the remaining ones, boosting Sharpe by ~0.15-0.25
"""
import numpy as np
from scipy import stats

def enbi_prediction_interval(
    ensemble_preds: np.ndarray,   # shape (n_models, n_samples, n_horizons, 3)
    alpha: float = 0.20,          # 80% conformal coverage
) -> tuple:
    """
    Returns (lower, upper) arrays of shape (n_samples, n_horizons, 3).
    Uses leave-one-out residuals across ensemble members.
    """
    n_models = ensemble_preds.shape[0]
    mean_pred = ensemble_preds.mean(axis=0)

    # Compute leave-one-out residuals
    residuals = []
    for i in range(n_models):
        loo_mean = np.delete(ensemble_preds, i, axis=0).mean(axis=0)
        residuals.append(np.abs(loo_mean - ensemble_preds[i]))
    residuals = np.stack(residuals, axis=0)

    # Quantile-based interval
    q = np.quantile(residuals, 1 - alpha, axis=0)
    lower = mean_pred - q
    upper = mean_pred + q
    return lower, upper


def conformal_trade_filter(
    ensemble_probs: np.ndarray,   # shape (n_models, n_samples, 3)
    alpha: float = 0.20,
    min_directional_edge: float = 0.05,  # require P(UP)-P(DOWN) > this
) -> np.ndarray:
    """
    Returns boolean mask of shape (n_samples,).
    True = take the trade. False = skip (conformal interval is ambiguous).

    Logic:
    1. Compute per-sample [lower, upper] for P(UP) and P(DOWN) using EnbPI
    2. "Take trade" if:
       - lower_P_UP > upper_P_DOWN + min_edge  (confident UP), OR
       - lower_P_DOWN > upper_P_UP + min_edge  (confident DOWN)
    3. Neutral signals always filtered out regardless
    """
    lower, upper = enbi_prediction_interval(ensemble_probs, alpha)
    mean_p = ensemble_probs.mean(axis=0)

    confident_up   = (lower[:, 1] > upper[:, 2] + min_directional_edge)
    confident_down = (lower[:, 2] > upper[:, 1] + min_directional_edge)
    not_neutral    = (mean_p.argmax(axis=1) != 0)

    return (confident_up | confident_down) & not_neutral
```

---

## STEP 11 — FULL v5 TRAINING PIPELINE
### File: `scripts/train_v5.py`

This is the main training script for IntelliStock v5. It must:

1. **Load data:** call `merge_features.py`'s `load_v5_sequences(ticker)` for
   all 90 tickers and concatenate into train/val/test splits respecting the
   temporal cutoff (2024-10-01). Train = pre-cutoff first 80%, Val = pre-cutoff
   last 20%, Test = post-cutoff. **Never shuffle. Always temporal.**

2. **Model:** instantiate `IntelliStockTFT` from `models_arch/tft_model.py`.

3. **Loss function (same weighted hybrid as v4, extended):**
   ```python
   def v5_loss(reg_pred, cls_pred, reg_true, cls_true, class_weights):
       huber = F.huber_loss(reg_pred, reg_true, delta=1.0)
       directional_penalty = torch.mean(F.relu(-reg_true * reg_pred))
       reg_loss = huber + 0.7 * directional_penalty

       # Focal loss instead of plain cross-entropy (helps with imbalance)
       focal = focal_loss(cls_pred, cls_true, class_weights, gamma=2.0)

       return 0.5 * reg_loss + 1.0 * focal
   ```
   Implement `focal_loss` from scratch (Focal Loss, Lin et al., ICCV 2017):
   `FL = -alpha_t * (1 - p_t)^gamma * log(p_t)`, gamma=2.0.

4. **5-seed ensemble training:**
   ```python
   SEEDS = [42, 7, 13, 21, 99]
   for seed in SEEDS:
       set_all_seeds(seed)
       model = IntelliStockTFT(config=TFT_CONFIG)
       trainer = pl.Trainer(
           max_epochs=50,
           callbacks=[EarlyStopping("val_loss", patience=10, restore_best_weights=True),
                      ModelCheckpoint(f"models/v5/seed_{seed}/")],
           precision="16-mixed",    # fp16 for RTX 3050
           gradient_clip_val=0.1,
           devices=1, accelerator="gpu",
       )
       trainer.fit(model, train_dl, val_dl)
   ```

5. **Walk-forward validation (5 folds):**
   Split pre-cutoff data into 5 chronological folds. For each fold, train on
   all preceding folds, evaluate on current fold. Report mean ± std per metric.
   Save fold results to `models/evaluation/v5_walkforward.csv`.

6. **After training, run evaluate_v2.py automatically.**

---

## STEP 12 — LONG-SHORT BACKTEST WITH PORTFOLIO CONSTRUCTION
### File: `scripts/backtest_v2.py`

Replace the v4 long-only "buy if UP signal" backtest with a proper long-short
strategy. This is the most important fix for the Sharpe problem.

```python
"""
IntelliStock v5 Backtest Engine
================================
Strategy:
- LONG  the UP-predicted stocks (weighted by half-Kelly)
- SHORT the DOWN-predicted stocks (weighted by half-Kelly)
- NEUTRAL predictions → cash (no position)
- Regime filter: scale exposure by VIX regime
- Conformal filter: only take trades that pass conformal_trade_filter()
- Sector cap: max 25% gross per sector
- Rebalance only when signal changes meaningfully (|delta_prob| > 0.10)

Transaction costs: 35 bps round-trip (realistic for NSE large-caps):
  STT: 10 bps on sell (delivery)
  Exchange charges: ~1.2 bps
  Stamp duty: 1.5 bps on buy
  SEBI charges: 0.1 bps
  Market impact slippage: ~22 bps (assumed)
  Total: ~35 bps

Short selling: use NSE single-stock futures for large-caps.
  Futures carry cost: ~7% annualized (approx 91-day T-bill rate in India)
  Deduct this daily from short positions.

Portfolio construction (run daily at close):
"""

def compute_half_kelly_weights(
    probs: np.ndarray,        # shape (n_stocks, 3), softmax probs [P_neutral, P_up, P_down]
    sigma: np.ndarray,        # shape (n_stocks,), annualized volatility
    max_position: float = 0.05,    # max 5% NAV per name
    target_vol: float = 0.12,      # target 12% annualized portfolio vol
) -> np.ndarray:
    """
    Returns signed position weights in [-max_position, +max_position].
    Positive = long, negative = short.
    Half-Kelly: w_i = 0.5 * (P_up - P_down) / sigma_i^2
    Then normalize so total gross exposure = target_vol / estimated_portfolio_vol.
    """
    edge = probs[:, 1] - probs[:, 2]          # P(up) - P(down)
    raw_kelly = 0.5 * edge / (sigma**2 + 1e-8)
    weights = np.clip(raw_kelly, -max_position, max_position)
    return weights


def vix_regime_scalar(vix_level: float) -> float:
    """Scale down gross exposure in high-volatility regimes."""
    if vix_level < 13:   return 1.2   # low vol: slight overweight
    elif vix_level < 20: return 1.0   # normal
    elif vix_level < 25: return 0.7   # elevated
    else:                return 0.3   # crisis: 30% of normal exposure


def apply_sector_cap(
    weights: np.ndarray,
    tickers: list,
    max_sector_gross: float = 0.25,
) -> np.ndarray:
    """Scale down weights in over-concentrated sectors."""
    from utils.config import SECTOR_MAP
    sector_gross = {}
    for t, w in zip(tickers, weights):
        s = SECTOR_MAP.get(t, "Other")
        sector_gross[s] = sector_gross.get(s, 0) + abs(w)
    for s, gross in sector_gross.items():
        if gross > max_sector_gross:
            scale = max_sector_gross / gross
            for i, t in enumerate(tickers):
                if SECTOR_MAP.get(t) == s:
                    weights[i] *= scale
    return weights


def run_backtest(
    predictions: pd.DataFrame,    # cols: [date, ticker, pred_5d, pred_22d, conf_5d, conf_22d, probs_5d_*, probs_22d_*]
    prices: pd.DataFrame,         # cols: [date, ticker, close, open, high, low]
    vix: pd.Series,               # indexed by date
    meta_model=None,              # optional meta-labeler
    conformal_mask: np.ndarray = None,
    initial_capital: float = 1_000_000,
    rebalance_freq: int = 5,       # rebalance every 5 trading days (weekly)
    cost_bps: float = 35,
    horizon: str = "5d",
) -> dict:
    """
    Full backtest loop. Returns dict with:
    {portfolio_value (pd.Series), trades (pd.DataFrame),
     metrics (dict with Sharpe, Sortino, Calmar, MaxDD, Turnover, HitRate, IC)}
    """
    pass  # Implement full loop

def compute_extended_metrics(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,   # Nifty 50 returns for same period
    n_bootstrap: int = 1000,
    risk_free_annual: float = 0.07, # India 10Y G-Sec ~7%
) -> dict:
    """
    Returns:
    - Sharpe (annualized, vs 7% rf) with 95% bootstrap CI
    - Sortino ratio
    - Calmar ratio (annualized return / max DD)
    - Max drawdown and time-to-recovery
    - Annual turnover
    - Information ratio (vs Nifty)
    - Information Coefficient (rank IC)
    - Hit rate by signal direction
    - Yearly Sharpe breakdown
    - VIX-regime-stratified Sharpe (low/mid/high VIX)
    - Sector-stratified IC

    NOTE on risk-free rate: ALWAYS use India 10Y G-Sec (~7%) as rf,
    NOT 0%. Using rf=0 inflates Sharpe by ~0.3-0.5 for Indian strategies.
    This is the most common error examiners catch.
    """
    pass  # Implement all metrics
```

---

## STEP 13 — EVALUATION v2 WITH STATISTICAL TESTS
### File: `scripts/evaluate_v2.py`

Implement all of these tests. Each one must print results with formatted output
AND save to `models/evaluation/v5_statistical_tests.csv`.

### 13A — Pesaran-Timmermann Directional Test
```python
def pesaran_timmermann_test(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """
    PT test (1992). Tests whether directional predictions are statistically
    better than chance. Returns {statistic, p_value, reject_H0}.
    H0: model has no directional forecasting ability.

    Formula:
    P_hat = mean(sign(actual) == sign(predicted))
    P_star = P_a * P_f + (1 - P_a) * (1 - P_f)
    where P_a = mean(actual > 0), P_f = mean(predicted > 0)
    Var_P_star = (2*P_a - 1)^2 * P_f*(1-P_f)/T + (2*P_f - 1)^2 * P_a*(1-P_a)/T
              + 4*P_a*P_f*(1-P_a)*(1-P_f)/T^2
    PT = (P_hat - P_star) / sqrt(Var_P_star) ~ N(0,1) under H0
    """
    pass
```

### 13B — Diebold-Mariano Test
```python
def diebold_mariano_test(
    errors1: np.ndarray,   # forecast errors from model 1
    errors2: np.ndarray,   # forecast errors from model 2 (baseline)
    h: int = 1,            # forecast horizon
    loss: str = "mse",     # "mse" or "mae"
) -> dict:
    """
    DM test (1995) with Harvey-Leybourne-Newbold small-sample correction.
    H0: models have equal predictive accuracy.
    Returns {statistic, p_value, reject_H0, better_model (1 or 2)}.
    """
    pass
```

### 13C — Information Coefficient
```python
def compute_ic(
    predicted_probs: pd.DataFrame,   # P(UP) - P(DOWN) per stock per day
    actual_returns: pd.DataFrame,    # actual returns per stock per day
    rolling_window: int = 60,
) -> pd.DataFrame:
    """
    Information Coefficient = Spearman rank correlation of predicted signal
    vs realized return, computed cross-sectionally for each date.
    Returns daily IC series, rolling mean IC, IC IR (mean/std).
    Benchmarks: IC > 0.03 interesting, > 0.05 good, > 0.08 excellent.
    """
    pass
```

### 13D — Bootstrap Sharpe CI
```python
def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    block_size: int = 22,     # preserve autocorrelation with block bootstrap
    risk_free_annual: float = 0.07,
) -> tuple:
    """
    Block bootstrap confidence interval for annualized Sharpe ratio.
    Returns (point_estimate, lower_ci, upper_ci).
    """
    pass
```

### 13E — Survivorship Bias Analysis
```python
def analyze_survivorship_bias(
    current_tickers: list,
    cutoff_year: int = 2014,
) -> dict:
    """
    Quantify the potential survivorship bias in the backtest.
    Current tickers are all survivors (still listed and liquid in 2024).
    Returns a warning dict with:
    - n_tickers_currently: 90
    - estimated_delistings: estimated number of tickers that were in the
      original 2014 universe but delisted before 2024 (look this up via
      BSE historical constituent data if available, else estimate)
    - bias_warning: "Your backtest universe consists of stocks that survived
      2014-2024. Actual returns for the 2014 universe would be lower.
      See Ranse (arXiv:2603.19380) for quantification on NSE."
    Print this prominently in all backtest output.
    """
    pass
```

---

## STEP 14 — ABLATION STUDY NOTEBOOK
### File: `notebooks/ablation_study.ipynb`

Create a Jupyter notebook that runs the full ablation table automatically.
Each row of the table adds one component. Run each row, record metrics, and
print/save the final table.

The ablation table must have these rows in this order:
```
Row 1:  v4 Baseline (BiLSTM+MHA, fixed-horizon labels, sentiment post-hoc overlay)
Row 2:  + Triple-barrier labels (replace fixed-horizon, keep all else same)
Row 3:  + Early sentiment fusion (8 sent features in (60,54) input, TFT backbone)
Row 4:  + BSE corporate event features (+8 features → (60,62))
Row 5:  + FII/DII flow features (+6 features → (60,68))
Row 6:  + Options PCR/IV features (+5 features → (60,73))
Row 7:  + MuRIL Hindi sentiment (replaces sent_muril_mean=0 with real scores)
Row 8:  + Sector graph attention layer (GATConv)
Row 9:  + Meta-labeling (trade/no-trade filter)
Row 10: + Conformal prediction trade filter (EnbPI)
Row 11: + Long-short portfolio + half-Kelly + vol-targeting + VIX regime filter
Row 12: Full v5 system (all components)
```

For each row, compute and record:
- 5d accuracy (%) with 95% CI
- 22d accuracy (%) with 95% CI
- PT test p-value (5d and 22d)
- DM test p-value vs v4 baseline
- IC mean ± std (22d)
- Sharpe (long-short, after costs) with 95% bootstrap CI
- Sortino ratio
- Calmar ratio
- Max drawdown (%)
- Annual turnover (%)

Save final table to `models/evaluation/v5_ablation_table.csv` and also render
it as a formatted HTML table in the notebook.

---

## STEP 15 — EXTEND predict.py FOR v5

Modify `scripts/predict.py` to support a `--version v5` flag. When `--version v5`:
1. Load all 73 features for the ticker (call `load_v5_sequences`)
2. Load all 5 v5 ensemble checkpoints from `models/v5/seed_*/`
3. Run ensemble → get mean class probs and regression preds
4. Run conformal filter → show whether this prediction clears the confidence bar
5. Run meta-labeler → show P(trade_is_correct)
6. Show the sentiment breakdown table (extended with BSE events, FII/DII)
7. Show options signals if available (PCR, IV skew, max pain)
8. Compute position sizing recommendation using half-Kelly formula
9. Show graph attention heatmap: top-3 most correlated stocks and their signals
10. Generate LLM narrative (existing Gemini/Claude/template pipeline)

Add a `--version v4` flag to preserve all existing v4 behavior unchanged.

---

## STEP 16 — REQUIREMENTS AND SANITY CHECKS

At the end of every script, add a `if __name__ == "__main__":` block that:
1. Runs a quick sanity check (small toy example or single-ticker test)
2. Prints a PASS/FAIL status
3. Logs to `logs/sanity_checks.log`

Implement a master `run_all.sh` bash script that runs the full pipeline in order:
```bash
#!/bin/bash
set -e
echo "=== IntelliStock v5 Full Pipeline ==="
python scripts/triple_barrier_labels.py --tickers all
python scripts/build_news_features.py   --tickers all
python scripts/build_bse_features.py    --tickers all --throttle
python scripts/build_options_features.py --tickers all
python scripts/build_fiidii_features.py
python scripts/merge_features.py        --tickers all
python scripts/train_v5.py              --seeds 42 7 13 21 99 --folds 5
python scripts/meta_labeling.py         --horizon 22d
python scripts/backtest_v2.py           --horizon 5d --horizon 22d
python scripts/evaluate_v2.py
jupyter nbconvert --to notebook --execute notebooks/ablation_study.ipynb
echo "=== Pipeline complete. Results in models/evaluation/ ==="
```

---

## CODING STANDARDS (apply to every file you create or modify)

1. **Type hints everywhere.** Every function must have full type annotations.
2. **No data leakage.** Any rolling statistic, scaler fit, or threshold computation
   must use `data.loc[:cutoff_date]` — never the full series. Add an assertion
   to verify this where it matters.
3. **fp16 by default.** All PyTorch training uses `precision="16-mixed"`. Add a
   fallback to fp32 if CUDA is unavailable.
4. **Batch size 32 default.** Sized for 4 GB VRAM with the 73-feature input.
   Add a `--batch-size` CLI arg so the user can lower it if OOM.
5. **Seed everything.** Implement `set_all_seeds(seed)` in `utils/config.py` that
   sets Python random, numpy, torch, torch.cuda, and cudnn deterministic mode.
6. **Graceful failure.** Every external data fetch (GDELT, BSE, NSE, options)
   must be wrapped in try/except with a meaningful fallback and logged to
   `logs/data_fetch.log`. The model must still train even if some data sources
   fail — just with those features set to neutral values.
7. **Progress bars.** Use `tqdm` for any loop over 10+ tickers or training epochs.
8. **CLI args.** Every script must accept `--tickers` (default: all from config),
   `--cutoff` (default: 2024-10-01), `--device` (default: auto-detect).
9. **Docstrings.** Every class and function gets a one-line docstring minimum.
10. **No breaking changes to v4.** The existing `scripts/preprocess_data.py`,
    `scripts/train_model.py`, and `scripts/predict.py` (v4 mode) must continue
    to work exactly as before. All v5 additions are additive, not replacements.

---

## EXPECTED METRICS AFTER FULL REBUILD

These are target ranges, not guarantees. Actual results depend on data quality.

| Metric | v4 Baseline | v5 Target | Notes |
|--------|-------------|-----------|-------|
| 5d accuracy | 33.34% | 40–44% | Triple-barrier + sentiment fusion |
| 22d accuracy | 35.35% | 42–46% | Same |
| PT test p-value (22d) | ~0.04 | < 0.001 | |
| IC (22d) | ~0.02 | 0.05–0.07 | Cross-sectional rank IC |
| Sharpe (long-only) | 0.54 | 0.8–1.0 | Kelly sizing + regime filter |
| Sharpe (long-short) | N/A | 1.0–1.3 | Add short positions |
| Max drawdown | ~35% | < 15% | Regime filter + sector cap |
| Calmar ratio | ~0.2 | ~0.7–1.0 | |

---

## IMPORTANT DISCLAIMERS (include these in the README.md you generate)

1. **Academic project only.** This system is NOT investment advice and must NOT
   be used to manage real capital without SEBI Research Analyst registration.
2. **Survivorship bias:** The 90 tickers are current NSE constituents and
   represent a survivor-biased universe. Real-world performance would be lower.
   See Ranse et al. (arXiv:2603.19380) for quantification.
3. **Past performance:** The backtest period (2014–2024) includes an unusually
   strong bull market in Indian equities. Future conditions may differ.
4. **Transaction costs:** The 35 bps round-trip cost is a conservative estimate
   for retail traders. Institutional execution would be cheaper.

---

## FINAL OUTPUT: GENERATE THESE FILES WHEN DONE

After implementing all steps, create:
1. `README.md` — complete project documentation with setup instructions,
   architecture diagram (ASCII), results table, and citation list
2. `models/evaluation/v5_ablation_table.csv` — full ablation results
3. `models/evaluation/v5_statistical_tests.csv` — DM, PT, IC results
4. `models/evaluation/v5_backtest_summary.csv` — all portfolio metrics
5. `PRESENTATION_TALKING_POINTS.md` — a cheat sheet of key points to say
   during the B.Tech viva, organized by likely examiner questions:
   - "How did you handle data leakage?"
   - "Why doesn't your model beat buy-and-hold?"
   - "What's novel about your contribution?"
   - "How do you know the improvement is statistically significant?"
   - "What is survivorship bias and did you address it?"
   - "How does the sentiment affect the prediction?"
   - "What would you do differently with more time?"

---
*IntelliStock v5 — B.Tech Final Year Project, Debasish Bhuyan*
*Generated instruction document for Claude Code (VS Code Extension)*
*Based on: Advances in Financial Machine Learning (López de Prado, 2018),*
*Temporal Fusion Transformers (Lim et al., IJF 2021),*
*PatchTST (Nie et al., ICLR 2023), FinGPT (Liang et al., arXiv:2412.10823),*
*Cross-Modal Temporal Fusion (Pei et al., arXiv:2504.13522),*
*EnbPI Conformal Prediction (Xu & Xie, ICML 2021)*
