"""
news.py
=======
Phase 3: collect financial news articles with the Exa API.

One Exa search per ticker (company name, last ``NEWS_LOOKBACK_DAYS`` days).
Nothing is invented: only what Exa returns is stored.

Output
------
    data/raw/news_articles.csv
    columns: article_id, ticker, exchange, source, title, text, url,
             published_at, query
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

import pandas as pd

import config

COLUMNS = [
    "article_id", "ticker", "exchange", "source", "title", "text",
    "url", "published_at", "query",
]


def _query_for(asset: dict) -> str:
    """A focused query: English name plus the listing code."""
    return f'{asset["name_en"]} ({asset["ticker"]}) stock news'


def _run_exa(query: str, dry_run: bool) -> list[dict]:
    print(f"\n[exa] query: {query!r}  numResults={8}  days={config.NEWS_LOOKBACK_DAYS}")
    if dry_run:
        print("[exa] DRY RUN - not calling the API.")
        return []

    from exa_py import Exa

    exa = Exa(api_key=config.require_exa())
    start = (datetime.now(timezone.utc) - timedelta(days=config.NEWS_LOOKBACK_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    result = exa.search(
        query,
        type="auto",
        num_results=8,
        start_published_date=start,
        contents={"text": {"max_characters": 1500}},
    )
    items = getattr(result, "results", None) or []
    print(f"[exa]   -> {len(items)} results")
    return [
        {
            "title": r.title,
            "url": r.url,
            "published_at": r.published_date,
            "text": getattr(r, "text", None) or "",
            "author": getattr(r, "author", None),
        }
        for r in items
    ]


def collect_all(ctx: dict | None = None) -> pd.DataFrame:
    dry_run = True if ctx is None else bool(ctx.get("dry_run", True))
    frames: list[pd.DataFrame] = []

    if not dry_run:
        config.require_exa()   # fail fast before looping over 10 tickers

    for asset in config.ASSETS:
        query = _query_for(asset)
        results = _run_exa(query, dry_run)
        rows = []
        for r in results:
            if not r.get("url"):
                continue
            article_id = "exa:" + hashlib.sha1(r["url"].encode("utf-8")).hexdigest()[:16]
            rows.append({
                "article_id": article_id,
                "ticker": asset["ticker"],
                "exchange": asset["exchange"],
                "source": (r.get("author") or "Exa"),
                "title": r.get("title") or "",
                "text": r.get("text") or "",
                "url": r["url"],
                "published_at": r.get("published_at"),
                "query": query,
            })
        if rows:
            frames.append(pd.DataFrame(rows, columns=COLUMNS))

    if dry_run:
        print("\n[dry run] news_articles.csv NOT written - pass --no-dry-run to collect.")
        return pd.DataFrame(columns=COLUMNS)

    if not frames:
        news = pd.DataFrame(columns=COLUMNS)
        print("\n[news] no articles returned by Exa.")
    else:
        news = pd.concat(frames, ignore_index=True)
        before = len(news)
        # the same article can surface for two tickers; keep one row per (ticker, url)
        news = news.drop_duplicates(subset=["ticker", "url"]).reset_index(drop=True)
        print(f"\n[news] {before} rows -> {len(news)} after de-duplication "
              f"(per ticker/url)")
        per = news.groupby("ticker").size().to_dict()
        print(f"[news] articles per ticker: {per}")

    news.to_csv(config.RAW_NEWS_PATH, index=False)
    print(f"[news] wrote {config.RAW_NEWS_PATH.relative_to(config.ROOT_DIR)}")
    return news


if __name__ == "__main__":
    collect_all({"dry_run": config.DRY_RUN})
