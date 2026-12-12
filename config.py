"""
config.py
=========
Central configuration for the Sentiment-Based Stock Prediction Agent.

This file is the single source of truth for:
  * the 10 target assets (HKEX + KRX) with their tickers, names, currencies
  * which social sources belong to which exchange
  * search keywords (English / Chinese / Korean) used for scraping
  * where raw / processed / result data lives on disk

Nothing here calls an API or costs money. Safe to import anywhere.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = DATA_DIR / "results"
CACHE_DIR = DATA_DIR / "cache"          # API + model caches (avoid re-paying)
MODELS_DIR = ROOT_DIR / "models"

for _d in (RAW_DIR, PROCESSED_DIR, RESULTS_DIR, CACHE_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Environment / secrets  (never hard-code keys)
# ---------------------------------------------------------------------------
load_dotenv(ROOT_DIR / ".env")

APIFY_API_TOKEN = os.getenv("APIFY_API_TOKEN", "").strip()
EXA_API_KEY = os.getenv("EXA_API_KEY", "").strip()

# How many days of social posts to collect (assignment: "last 10 days").
SOCIAL_LOOKBACK_DAYS = int(os.getenv("SOCIAL_LOOKBACK_DAYS", "10"))
# How many days of news to collect.
NEWS_LOOKBACK_DAYS = int(os.getenv("NEWS_LOOKBACK_DAYS", "10"))
# Historical price history window (trading days ~ 1 year).
PRICE_HISTORY_PERIOD = os.getenv("PRICE_HISTORY_PERIOD", "1y")

# Safety switch: when True, scrapers only BUILD and PRINT the Apify payloads,
# they never actually start a (paid) actor run.
DRY_RUN = os.getenv("DRY_RUN", "true").lower() in {"1", "true", "yes"}

# ---------------------------------------------------------------------------
# APIFY ACTORS  -- real, verified actor IDs (checked against the Apify store)
# ---------------------------------------------------------------------------
# HK forum: LIHKG (Hong Kong's busiest forum). Input schema verified.
APIFY_LIHKG_ACTOR = os.getenv(
    "APIFY_LIHKG_ACTOR", "claude_code_reviewer/lihkg-scraper-en"
)
# KR forum: Naver Finance stock discussion board (종목토론실). Verified.
APIFY_NAVER_ACTOR = os.getenv(
    "APIFY_NAVER_ACTOR", "hgservices/naver-stock-discussion-scraper"
)
# Telegram: generic public-channel message scraper. Verified input/output schema.
APIFY_TELEGRAM_ACTOR = os.getenv(
    "APIFY_TELEGRAM_ACTOR", "truefetch/telegram-channel-message"
)

# Telegram public channels to read (one actor run per channel).
# Comma-separated bare handles WITHOUT the leading @. LEFT EMPTY BY DEFAULT:
#   we do NOT invent channel handles. Fill these in .env with channels you
#   know are public and relevant to the market. If empty, Telegram is skipped
#   for that exchange and this is reported (not faked).
TELEGRAM_HK_CHANNELS = [
    c.strip() for c in os.getenv("TELEGRAM_HK_CHANNELS", "").split(",") if c.strip()
]
TELEGRAM_KR_CHANNELS = [
    c.strip() for c in os.getenv("TELEGRAM_KR_CHANNELS", "").split(",") if c.strip()
]

# ---------------------------------------------------------------------------
# ASSETS  -- the 10 target stocks
# ---------------------------------------------------------------------------
# ticker       : Yahoo Finance symbol (used by yfinance + stored as Ticker)
# code         : exchange-native numeric code (used by Naver / LIHKG queries)
# name_en/zh/ko: company names in the three relevant languages
# exchange     : "HKEX" or "KRX"
# currency     : trading currency
# tz           : exchange timezone (used for session alignment)
ASSETS = [
    # ---------------- HKEX ----------------
    {
        "ticker": "0700.HK", "code": "0700", "exchange": "HKEX", "currency": "HKD",
        "name_en": "Tencent", "name_zh": "騰訊", "name_ko": "텐센트",
        "tz": "Asia/Hong_Kong",
        "keywords": ["Tencent", "0700", "騰訊", "腾讯", "$0700"],
    },
    {
        "ticker": "9988.HK", "code": "9988", "exchange": "HKEX", "currency": "HKD",
        "name_en": "Alibaba", "name_zh": "阿里巴巴", "name_ko": "알리바바",
        "tz": "Asia/Hong_Kong",
        "keywords": ["Alibaba", "9988", "阿里巴巴", "阿里", "$9988"],
    },
    {
        "ticker": "1810.HK", "code": "1810", "exchange": "HKEX", "currency": "HKD",
        "name_en": "Xiaomi", "name_zh": "小米", "name_ko": "샤오미",
        "tz": "Asia/Hong_Kong",
        "keywords": ["Xiaomi", "1810", "小米", "$1810"],
    },
    {
        "ticker": "3690.HK", "code": "3690", "exchange": "HKEX", "currency": "HKD",
        "name_en": "Meituan", "name_zh": "美團", "name_ko": "메이투안",
        "tz": "Asia/Hong_Kong",
        "keywords": ["Meituan", "3690", "美團", "美团", "$3690"],
    },
    {
        "ticker": "0005.HK", "code": "0005", "exchange": "HKEX", "currency": "HKD",
        "name_en": "HSBC", "name_zh": "滙豐", "name_ko": "HSBC",
        "tz": "Asia/Hong_Kong",
        "keywords": ["HSBC", "0005", "滙豐", "汇丰", "$0005"],
    },
    # ---------------- KRX ----------------
    {
        "ticker": "005930.KS", "code": "005930", "exchange": "KRX", "currency": "KRW",
        "name_en": "Samsung Electronics", "name_zh": "三星電子", "name_ko": "삼성전자",
        "tz": "Asia/Seoul",
        "keywords": ["Samsung Electronics", "005930", "삼성전자", "삼전", "Samsung"],
    },
    {
        "ticker": "000660.KS", "code": "000660", "exchange": "KRX", "currency": "KRW",
        "name_en": "SK Hynix", "name_zh": "SK海力士", "name_ko": "SK하이닉스",
        "tz": "Asia/Seoul",
        "keywords": ["SK Hynix", "000660", "SK하이닉스", "하이닉스", "Hynix"],
    },
    {
        "ticker": "005380.KS", "code": "005380", "exchange": "KRX", "currency": "KRW",
        "name_en": "Hyundai Motor", "name_zh": "現代汽車", "name_ko": "현대차",
        "tz": "Asia/Seoul",
        "keywords": ["Hyundai Motor", "005380", "현대차", "현대자동차", "Hyundai"],
    },
    {
        "ticker": "373220.KS", "code": "373220", "exchange": "KRX", "currency": "KRW",
        "name_en": "LG Energy Solution", "name_zh": "LG新能源", "name_ko": "LG에너지솔루션",
        "tz": "Asia/Seoul",
        "keywords": ["LG Energy Solution", "373220", "LG에너지솔루션", "LG엔솔", "엔솔"],
    },
    {
        "ticker": "035420.KS", "code": "035420", "exchange": "KRX", "currency": "KRW",
        "name_en": "NAVER", "name_zh": "NAVER", "name_ko": "네이버",
        "tz": "Asia/Seoul",
        "keywords": ["NAVER", "035420", "네이버", "Naver"],
    },
]

TICKERS = [a["ticker"] for a in ASSETS]
ASSET_BY_TICKER = {a["ticker"]: a for a in ASSETS}

EXCHANGES = ["HKEX", "KRX"]

# ---------------------------------------------------------------------------
# SOCIAL SOURCES per exchange
# ---------------------------------------------------------------------------
# Each entry: (source_name, platform_label)
SOCIAL_SOURCES = {
    "HKEX": ["LIHKG", "Telegram"],
    "KRX": ["NaverDiscussion", "Telegram"],
}

# Which assets (by exchange) each forum-based source can target
def korean_stocks():
    return [a for a in ASSETS if a["exchange"] == "KRX"]


def hk_stocks():
    return [a for a in ASSETS if a["exchange"] == "HKEX"]


# ---------------------------------------------------------------------------
# SENTIMENT MODEL
# ---------------------------------------------------------------------------
# DistilBERT fine-tuned on 17+ languages incl. English, Chinese, Korean.
# Output classes: Very Negative, Negative, Neutral, Positive, Very Positive.
SENTIMENT_MODEL_NAME = os.getenv(
    "SENTIMENT_MODEL_NAME", "tabularisai/multilingual-sentiment-analysis"
)
# 5-class -> signed score in [-1, +1]
SENTIMENT_CLASS_TO_SCORE = {
    "Very Negative": -1.0,
    "Negative": -0.5,
    "Neutral": 0.0,
    "Positive": 0.5,
    "Very Positive": 1.0,
}
# classifier decision bands used everywhere in the project
SENTIMENT_BANDS = {"negative": (-1.0, -0.15), "neutral": (-0.15, 0.15), "positive": (0.15, 1.0)}


def sentiment_label(score: float | None) -> str:
    """Map a numeric score to Negative / Neutral / Positive (or 'Missing')."""
    if score is None:
        return "Missing"
    if score <= SENTIMENT_BANDS["negative"][1]:
        return "Negative"
    if score >= SENTIMENT_BANDS["positive"][0]:
        return "Positive"
    return "Neutral"


# ---------------------------------------------------------------------------
# FILE PATHS (outputs)
# ---------------------------------------------------------------------------
RAW_SOCIAL_PATH = RAW_DIR / "social_posts.csv"
RAW_NEWS_PATH = RAW_DIR / "news_articles.csv"
RAW_PRICES_PATH = RAW_DIR / "prices.csv"
SENTIMENT_SOCIAL_PATH = PROCESSED_DIR / "social_with_sentiment.csv"
SENTIMENT_NEWS_PATH = PROCESSED_DIR / "news_with_sentiment.csv"
DAILY_FEATURES_PATH = PROCESSED_DIR / "daily_features.csv"
PREDICTIONS_PATH = RESULTS_DIR / "predictions.csv"
EVALUATION_PATH = RESULTS_DIR / "evaluation.csv"
REPORT_PATH = RESULTS_DIR / "final_report.csv"


def require_apify() -> str:
    """Return the Apify token or raise a helpful error."""
    if not APIFY_API_TOKEN:
        raise RuntimeError(
            "APIFY_API_TOKEN is missing. Copy .env.example to .env and add your token."
        )
    return APIFY_API_TOKEN


def require_exa() -> str:
    """Return the Exa key or raise a helpful error."""
    if not EXA_API_KEY:
        raise RuntimeError(
            "EXA_API_KEY is missing. Copy .env.example to .env and add your key."
        )
    return EXA_API_KEY


if __name__ == "__main__":
    print(f"{len(ASSETS)} assets configured:")
    for a in ASSETS:
        print(f"  {a['exchange']:<5} {a['ticker']:<11} {a['name_en']:<22} {a['currency']}")
    print("\nSocial sources:")
    for ex, srcs in SOCIAL_SOURCES.items():
        print(f"  {ex}: {', '.join(srcs)}")
    print(f"\nDRY_RUN = {DRY_RUN}")
    print(f"Apify token set: {bool(APIFY_API_TOKEN)} | Exa key set: {bool(EXA_API_KEY)}")
