# Sentiment-Based Stock Price Prediction Agent for Hong Kong and South Korean Markets

A Python pipeline that collects **social media posts**, **financial news** and
**historical prices** for 10 HKEX / KRX stocks, turns multilingual text into a
sentiment score, engineers market features, and predicts the **next trading
day's closing price** using three models (naive baseline, market-only,
sentiment-enhanced).

> ⚠️ **Research prototype / internship assessment.** Predictions are
> experimental signals, **not investment advice**. Only 10 days of social posts
> are collected, so the sentiment-enhanced model is reported as *experimental*
> unless genuine historical sentiment is available.

---

## 1. Assets

| Exchange | Ticker | Company | Currency |
|---|---|---|---|
| HKEX | 0700.HK | Tencent | HKD |
| HKEX | 9988.HK | Alibaba | HKD |
| HKEX | 1810.HK | Xiaomi | HKD |
| HKEX | 3690.HK | Meituan | HKD |
| HKEX | 0005.HK | HSBC | HKD |
| KRX | 005930.KS | Samsung Electronics | KRW |
| KRX | 000660.KS | SK Hynix | KRW |
| KRX | 005380.KS | Hyundai Motor | KRW |
| KRX | 373220.KS | LG Energy Solution | KRW |
| KRX | 035420.KS | NAVER | KRW |

## 2. Data sources

| Stage | Tool | Source | Notes |
|---|---|---|---|
| Social (HK) | Apify `claude_code_reviewer/lihkg-scraper-en` | LIHKG | keyword search, last 10 days |
| Social (KR) | Apify `hgservices/naver-stock-discussion-scraper` | Naver Finance 종목토론실 | per stock code |
| Social (HK/KR) | Apify `truefetch/telegram-channel-message` | Telegram public channels | handles set in `.env` |
| News | Exa | Web news | per ticker, last 10 days |
| Prices | yfinance | Yahoo Finance | ~1 year daily OHLCV |

**Daum Finance forum:** no working Apify actor was found for it, so each
exchange uses **two working sources** (forum + Telegram) instead.

## 3. Project layout

```
stock-ai-agent/
├── main.py          # CLI pipeline driver
├── config.py        # assets, sources, keywords, paths
├── scraper.py       # Apify social scraping (LIHKG / Naver / Telegram)
├── news.py          # Exa news ingestion
├── market_data.py   # yfinance prices
├── sentiment.py     # multilingual sentiment (EN / ZH / KO)
├── features.py      # daily aggregation + technical indicators
├── prediction.py    # 3 models, walk-forward validation, final report
├── dashboard.py     # Streamlit + Plotly dashboard
├── requirements.txt
├── .env.example
├── .gitignore
├── data/{raw,processed,results,cache}
└── models/
```

## 4. Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Configure secrets
cp .env.example .env
#   -> edit .env and paste your APIFY_API_TOKEN and EXA_API_KEY

# 4. Sanity check (no API calls)
python main.py config
```

## 5. Running the pipeline

There are two modes:

* **Dry run** (default, `DRY_RUN=true`): scrapers *print* the exact Apify
  payloads but never start a paid run.
* **Live**: pass `--no-dry-run` to actually call Apify / Exa.

```bash
# Phase 2 - prices (free)
python main.py prices

# Phase 3 - first inspect what would be sent (free)
python main.py social            # dry run -> prints payloads
python main.py news              # dry run -> prints queries

# Phase 3 - real collection (costs credits; run only when you're ready)
python main.py social --no-dry-run
python main.py news   --no-dry-run

# Phase 4 - sentiment
python main.py sentiment

# Phase 5 - features + models
python main.py features
python main.py predict
python main.py report

# Phase 6 - dashboard
python main.py dashboard         # or: streamlit run dashboard.py
```

## 6. Outputs

| File | Contents |
|---|---|
| `data/raw/social_posts.csv` | normalised social posts |
| `data/raw/news_articles.csv` | news articles |
| `data/raw/prices.csv` | daily OHLCV |
| `data/processed/social_with_sentiment.csv` | posts + sentiment score/label |
| `data/processed/news_with_sentiment.csv` | news + sentiment |
| `data/processed/daily_features.csv` | per-day feature matrix |
| `data/results/predictions.csv` | predictions + evaluation |
| `data/results/evaluation.csv` | per-ticker holdout metrics (MAE/RMSE/MAPE/direction) |
| `data/results/next_session_forecast.csv` | live forecast for the next session |
| `data/results/final_report.csv` | per-stock summary (export) |

## 7. Method notes (for the demo)

* **No look-ahead:** posts/news are assigned to the trading session *after*
  they were published (an article after HK close → next session). Features use
  only data available at the prediction timestamp.
* **Chronological split / walk-forward:** the time series is never shuffled.
* **Metrics:** MAE, RMSE, directional accuracy, compared against a naive
  "tomorrow = today" baseline.
* **Missing ≠ Neutral:** a stock/day with no posts gets `missing` sentiment,
  not a `0.0` neutral score. A sentiment feature needs at least 20 observed
  values in a training window before the model may use it, and predictions are
  bounded by the stock's own historically observed next-day moves.
* **Models:** `StandardScaler → RidgeCV` on fractional next-day-return targets
  (clipped to ±10% in training so one volatile day cannot dominate).
* **Sentiment model:** `tabularisai/multilingual-sentiment-analysis`
  (DistilBERT; English + Traditional/Simplified Chinese + Korean → 5 classes
  mapped to −1…+1).
* **Limitations:** 10 days of social data is far too short to train a reliable
  sentiment model; the sentiment-enhanced comparison is labelled *experimental*.

## 8. Assignment checklist

- [x] Phase 1 — setup & config
- [x] Phase 2 — price collection
- [x] Phase 3 — Apify social + Exa news
- [x] Phase 4 — cleaning, timestamp alignment, sentiment
- [x] Phase 5 — features, models, validation, per-stock report
- [x] Phase 6 — Streamlit dashboard + CSV export
- [ ] Phase 7 — end-to-end test, docs, submission

> Note: the free Apify plan hit its monthly usage cap after the first LIHKG /
> Naver runs, so the already-paid runs were recovered with
> `python scripts/harvest_runs.py`. HK social coverage is therefore thin
> (LIHKG threads are mostly titles, not replies) — the report shows coverage
> per stock instead of hiding it.
