# StockSense — Stock Market Predictor

A multimodal deep learning system that fuses **price time-series (LSTM)** with **news sentiment (FinBERT)** to predict next-day stock returns for S&P 500 tickers.

---

## Overview

StockSense uses a **two-tower neural architecture** trained on historical OHLCV price data and financial news headlines. The price tower processes 60-day rolling windows through stacked LSTMs; the sentiment tower encodes daily FinBERT scores through dense layers. Both towers are fused at a concatenation layer to produce a single next-day return prediction.

> **Target:** `Return₁ₐ = (Next_Close / Close) − 1`

---

## Architecture

```
Price Input (60 days × 8 features)        News Sentiment Input (3 features)
         │                                          │
   LSTM (96 units)                          Dense (32, ReLU)
   Dropout (0.2)                            Dropout (0.2)
   LSTM (48 units)                          Dense (16, ReLU)
   Dropout (0.2)                                   │
   Dense (32, ReLU)                                │
   Dense (16, ReLU)                                │
         └──────────────── Concat ─────────────────┘
                               │
                         Dense (32, ReLU)
                         Dropout (0.2)
                         Dense (1, Linear)  ← predicted return
```

**Price features:** Open, High, Low, Close, Volume, SMA-7, SMA-21, Vol-7  
**Sentiment features:** FinBERT positive, neutral, negative scores (daily mean per ticker)

---

## Data Sources

| Source | Description |
|--------|-------------|
| `all_stocks_5yr.csv` | 5-year OHLCV price data for S&P 500 tickers (619,040 rows) |
| `sp500_headlines_2008_2024.csv` | S&P 500 news headlines 2008–2024 (19,127 rows) |
| **NewsAPI** | Live headlines fetched per ticker at runtime (up to 100/ticker) |
| **yfinance** | Fallback price data fetcher for any ticker not in the uploaded CSV |

---

## Setup

### Requirements

```bash
pip install transformers==4.36.2 yfinance newsapi-python ta tensorflow
```

> **Note:** `transformers==4.36.2` is pinned for FinBERT compatibility. A dependency conflict with `sentence-transformers>=4.41.0` will be flagged by pip but does not affect functionality.

### Configuration

Edit the config block at the top of the notebook before running:

```python
TICKERS          = ["AAPL", "TSLA", "AMZN"]   # tickers to train on
SEQ_LEN          = 60                          # LSTM lookback window (days)
BATCH_SIZE       = 32
EPOCHS           = 12
NEWSAPI_KEY      = "your_key_here"             # get from newsapi.org
MAX_NEWSAPI_ARTICLES = 100                     # per ticker
SAMPLE_NEWSCSV_LIMIT = None                    # set an int to limit FinBERT scoring
```

---

## Usage

1. Open the notebook in **Google Colab**.
2. Run cell 0 to install dependencies.
3. When prompted, upload:
   - A **news CSV** with columns: `Title`, `Date` (and optionally `CP` for closing price)
   - A **price CSV** with columns: `date`, `open`, `high`, `low`, `close`, `volume`, `ticker`
4. The notebook will:
   - Score all headlines with FinBERT
   - Aggregate daily sentiment per ticker
   - Engineer technical features (SMA-7, SMA-21, Vol-7)
   - Build sequences and train a two-tower model per ticker
   - Plot **Actual vs. Predicted next-day close** for each ticker

---

## Results

Trained on AAPL and AMZN (5-year data, 80/20 time-series split, 240 test rows each):

| Ticker | Test MSE | R² |
|--------|----------|----|
| AAPL | 1.478e-04 | 0.0010 |
| AMZN | 1.997e-04 | 0.0003 |
| TSLA | — | skipped (no data in price CSV) |

> The near-zero R² values are expected and consistent with the efficient market hypothesis. The model learns to track the scale and distribution of returns rather than beat the market. These metrics reflect a baseline; the architecture is designed for extensibility (more features, longer training, richer sentiment sources).

---

## Known Issues & Fixes

| Issue | Cause | Fix |
|-------|-------|-----|
| `yfinance error for AAPL 'Date'` | MultiIndex column flattening bug in newer yfinance | Already handled in the notebook via `MultiIndex` check; tickers fall back to uploaded CSV |
| `FutureWarning: fillna with 'method'` | Deprecated pandas API in pandas ≥ 2.0 | Replace `.fillna(method="bfill")` with `.bfill()` |
| `sentence-transformers` conflict | Pinned `transformers==4.36.2` | Safe to ignore; does not break FinBERT |
| TSLA rows = 0 | TSLA not present in `all_stocks_5yr.csv` | Add TSLA rows to price CSV or rely on yfinance fallback |

---

## File Structure

```
stocksense/
├── stocksense_notebook.ipynb     # Main Colab notebook
├── README.md                     # This file
├── data/
│   ├── all_stocks_5yr.csv        # Price data (upload at runtime)
│   └── sp500_headlines_2008_2024.csv  # News headlines (upload at runtime)
└── outputs/
    └── debug_merged_prices_sentiment.csv  # Auto-generated merged dataset preview
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.12 |
| Deep Learning | TensorFlow / Keras 2.20 |
| NLP Sentiment | ProsusAI/FinBERT (HuggingFace Transformers) |
| Price Data | yfinance + uploaded CSVs |
| News Data | NewsAPI + uploaded CSV |
| Feature Engineering | pandas, scikit-learn (MinMaxScaler) |
| Environment | Google Colab |

---

## Author

**Ahmed** — BSDS-02A, NUST  
Built as part of the **StockSense** project at the intersection of data science and AI-powered automation.
