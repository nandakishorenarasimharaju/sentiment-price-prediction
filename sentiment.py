"""
sentiment.py
============
Phase 4: multilingual sentiment scoring (English / Traditional & Simplified
Chinese / Korean).

Two back-ends, chosen automatically:

1. **Transformer** (preferred): ``tabularisai/multilingual-sentiment-analysis``
   (DistilBERT, 5 classes: Very Negative / Negative / Neutral / Positive /
   Very Positive) mapped to −1 … +1. Requires ``transformers`` + ``torch``,
   which may not have a wheel for every platform (e.g. Python 3.13 on Intel
   macOS) — see requirements.txt.

2. **Lexicon fallback** (always available): VADER for English, plus compact
   Chinese and Korean financial lexicons (negation + intensifier aware). The
   file records which back-end produced each score so results stay honest.

Outputs
-------
    data/processed/social_with_sentiment.csv
    data/processed/news_with_sentiment.csv

Each row gets: ``sentiment`` (float in [-1, 1]) and ``sentiment_label``.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

import pandas as pd

import config

# ---------------------------------------------------------------------------
# Transformer back-end (optional)
# ---------------------------------------------------------------------------
_TRANSFORMER_AVAILABLE = False
try:  # pragma: no cover - depends on the platform
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch  # noqa: F401
    from transformers import pipeline as hf_pipeline

    _TRANSFORMER_AVAILABLE = True
except Exception:  # ImportError or OSError (no torch wheel, etc.)
    _TRANSFORMER_AVAILABLE = False


@lru_cache(maxsize=1)
def _classifier():
    """Lazily load the HF sentiment pipeline (cached across calls)."""
    return hf_pipeline(
        "sentiment-analysis",
        model=config.SENTIMENT_MODEL_NAME,
        truncation=True,
        max_length=512,
        device=-1,
    )


def back_end() -> str:
    """Name of the sentiment back-end that will actually be used."""
    return "transformer" if _TRANSFORMER_AVAILABLE else "lexicon"


# ---------------------------------------------------------------------------
# Lexicon fallback
# ---------------------------------------------------------------------------
# Weights are intentionally modest; matching is substring-based after
# lower-casing, so Traditional/Simplified variants and stems are listed.
_ZH_LEXICON = {
    # bullish
    "利好": 1.0, "大涨": 1.0, "大漲": 1.0, "涨停": 1.0, "漲停": 1.0, "飙升": 1.0,
    "飆升": 1.0, "创新高": 1.0, "創新高": 1.0, "突破": 0.5, "看涨": 0.8, "看漲": 0.8,
    "买入": 0.8, "買入": 0.8, "增持": 0.7, "上涨": 0.8, "上漲": 0.8, "涨": 0.5,
    "漲": 0.5, "反弹": 0.6, "反彈": 0.6, "牛市": 0.8, "牛": 0.4, "利好出尽": -0.3,
    "强劲": 0.7, "強勁": 0.7, "超预期": 0.8, "超預期": 0.8, "分红": 0.5, "分紅": 0.5,
    "回购": 0.7, "回購": 0.7, "盈利": 0.6, "赚": 0.5, "賺": 0.5, "好": 0.3,
    # bearish
    "利空": -1.0, "大跌": -1.0, "跌停": -1.0, "暴跌": -1.0, "崩盘": -1.0,
    "崩盤": -1.0, "创新低": -1.0, "創新低": -1.0, "看跌": -0.8, "卖出": -0.8,
    "賣出": -0.8, "减持": -0.7, "減持": -0.7, "下跌": -0.8, "跌": -0.5, "亏损": -0.8,
    "虧損": -0.8, "熊市": -0.8, "熊": -0.4, "负面": -0.7, "負面": -0.7, "下调": -0.7,
    "下調": -0.7, "差": -0.5, "风险": -0.4, "風險": -0.4, "诉讼": -0.6, "訴訟": -0.6,
    "裁员": -0.8, "裁員": -0.8, "调查": -0.5, "調查": -0.5, "退市": -1.0,
}

_KO_LEXICON = {
    "상승": 0.8, "급등": 1.0, "호재": 1.0, "매수": 0.8, "매수의견": 0.9, "목표가 상향": 0.9,
    "신고가": 1.0, "돌파": 0.5, "강세": 0.8, "상한가": 1.0, "실적 개선": 0.8, "흑자": 0.7,
    "배당": 0.5, "자사주": 0.6, "수주": 0.6, "좋": 0.3, "반등": 0.6, "올라": 0.5,
    "하락": -0.8, "급락": -1.0, "악재": -1.0, "매도": -0.8, "매도의견": -0.9,
    "목표가 하향": -0.9, "신저가": -1.0, "약세": -0.8, "하한가": -1.0, "적자": -0.7,
    "실적 악화": -0.8, "리스크": -0.4, "소송": -0.6, "조사": -0.5, "상장폐지": -1.0,
    "떨어": -0.5, "나빠": -0.5,
}

_NEGATORS = (
    "not", "no", "never", "don't", "dont", "doesn't", "isn't", "aren't",
    "won't", "can't", "cannot", "不", "沒", "没", "毫無", "毫无", "無法", "无法",
    "안 ", "못", "없", "않",
)
_INTENSIFIERS = {
    "very": 1.5, "extremely": 1.5, "huge": 1.5, "massive": 1.5, "so": 1.3,
    "非常": 1.5, "極": 1.5, "极": 1.5, "十分": 1.4, "매우": 1.5, "엄청": 1.5,
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")


def _vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


@lru_cache(maxsize=1)
def _vader_cached():
    return _vader()


def _sentiment_english_lexicon(text: str) -> float:
    return float(_vader_cached().polarity_scores(text)["compound"])


def _has_negator(text: str, idx: int, window: int = 6) -> bool:
    start = max(0, idx - window)
    context = text[start:idx]
    return any(neg in context for neg in _NEGATORS)


def _intensifier_factor(text: str, idx: int, window: int = 6) -> float:
    start = max(0, idx - window)
    context = text[start:idx]
    factor = 1.0
    for word, mult in _INTENSIFIERS.items():
        if word in context:
            factor = max(factor, mult)
    return factor


def _lexicon_score(text: str, lexicon: dict[str, float]) -> tuple[float, int]:
    """Sum weighted lexicon hits. Returns (score, number_of_matches)."""
    text_l = text.lower()
    total, hits = 0.0, 0
    for word, weight in lexicon.items():
        idx = text_l.find(word)
        while idx != -1:
            val = weight
            if _has_negator(text_l, idx):
                val = -val * 0.7
            val *= _intensifier_factor(text_l, idx)
            total += val
            hits += 1
            idx = text_l.find(word, idx + len(word))
    return total, hits


def _sentiment_lexicon(text: str | None) -> float:
    """
    Language-aware lexicon sentiment in [-1, 1].

    Score = weighted evidence, squashed with tanh so that many hits converge
    to ±1 without earlier hits dominating.
    """
    if not isinstance(text, str) or not text.strip():
        return 0.0
    text = text.strip()[:2000]

    has_cjk = bool(_CJK_RE.search(text))
    has_ko = bool(_HANGUL_RE.search(text))
    has_latin = bool(re.search(r"[A-Za-z]", text))

    scores: list[float] = []
    if has_ko:
        s, n = _lexicon_score(text, _KO_LEXICON)
        if n:
            import math

            scores.append(math.tanh(s / max(1.0, n * 0.8)))
    if has_cjk:
        s, n = _lexicon_score(text, _ZH_LEXICON)
        if n:
            import math

            scores.append(math.tanh(s / max(1.0, n * 0.8)))
    if has_latin:
        scores.append(_sentiment_english_lexicon(text))

    if not scores:
        return 0.0
    return max(-1.0, min(1.0, sum(scores) / len(scores)))


# ---------------------------------------------------------------------------
# Public scoring API
# ---------------------------------------------------------------------------
def score_texts(texts: list[str], batch_size: int = 32) -> list[float]:
    """Score a list of texts with the best available back-end."""
    texts = [t if isinstance(t, str) else "" for t in texts]
    if not texts:
        return []

    if _TRANSFORMER_AVAILABLE:
        clf = _classifier()
        scores: list[float] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            safe = [t.strip()[:1000] or "neutral" for t in chunk]
            try:
                out = clf(safe)
            except Exception as exc:  # model/runtime error -> fall back for chunk
                print(f"  ! transformer failed ({exc}); using lexicon for this chunk")
                scores.extend(_sentiment_lexicon(t) for t in chunk)
                continue
            for res in out:
                scores.append(config.SENTIMENT_CLASS_TO_SCORE.get(res["label"], 0.0))
        return scores

    return [_sentiment_lexicon(t) for t in texts]


def _score_frame(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    df = df.copy()
    df[text_col] = df[text_col].fillna("").astype(str)
    df["sentiment"] = score_texts(df[text_col].tolist())
    df["sentiment_label"] = df["sentiment"].map(config.sentiment_label)
    df["sentiment_backend"] = back_end()
    return df


def score_social() -> pd.DataFrame | None:
    path = config.RAW_SOCIAL_PATH
    if not path.exists():
        print(f"[sentiment] {path.name} not found - run `python main.py social` first.")
        return None
    df = pd.read_csv(path)
    if df.empty:
        print("[sentiment] social_posts.csv is empty - nothing to score.")
        return None

    print(f"[sentiment] scoring {len(df)} social posts with the {back_end()} backend ...")
    df = _score_frame(df, "text")
    df.to_csv(config.SENTIMENT_SOCIAL_PATH, index=False)
    print(f"[sentiment] wrote {config.SENTIMENT_SOCIAL_PATH.relative_to(config.ROOT_DIR)}")
    _print_summary(df, "social")
    return df


def score_news() -> pd.DataFrame | None:
    path = config.RAW_NEWS_PATH
    if not path.exists():
        print(f"[sentiment] {path.name} not found - run `python main.py news` first.")
        return None
    df = pd.read_csv(path)
    if df.empty:
        print("[sentiment] news_articles.csv is empty - nothing to score.")
        return None

    text_col = "text" if "text" in df.columns else "title"
    df["text"] = (
        df.get("title", "").fillna("").astype(str)
        + ". "
        + df.get("text", "").fillna("").astype(str)
    ).str.strip()

    print(f"[sentiment] scoring {len(df)} news articles with the {back_end()} backend ...")
    df = _score_frame(df, text_col)
    df.to_csv(config.SENTIMENT_NEWS_PATH, index=False)
    print(f"[sentiment] wrote {config.SENTIMENT_NEWS_PATH.relative_to(config.ROOT_DIR)}")
    _print_summary(df, "news")
    return df


def _print_summary(df: pd.DataFrame, label: str) -> None:
    counts = df["sentiment_label"].value_counts().to_dict()
    print(f"[sentiment] {label} label distribution: {counts}")
    if "ticker" in df.columns:
        per = df.groupby("ticker")["sentiment"].agg(["count", "mean"]).round(3)
        print(per.to_string())


def run_all() -> None:
    score_social()
    score_news()


if __name__ == "__main__":
    run_all()
