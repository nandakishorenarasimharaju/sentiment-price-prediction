"""
scraper.py
==========
Phase 3: collect social-media posts with Apify actors.

Sources
-------
* HKEX: ``claude_code_reviewer/lihkg-scraper-en``  (LIHKG keyword search)
* KRX : ``hgservices/naver-stock-discussion-scraper`` (Naver 종목토론실)
* HKEX & KRX: ``truefetch/telegram-channel-message`` (public Telegram channels,
  only channels you list in ``TELEGRAM_*_CHANNELS`` — none are invented)

Safety
------
``DRY_RUN`` (default ``true``) makes every function *build and print* the
exact actor input instead of starting a (paid) Apify run. Nothing is charged
until you pass ``--no-dry-run``.

Attribution
-----------
Forum / Telegram posts are not taggable per stock, so each post is assigned to
the **best-matching asset of its exchange** by keyword hits (English, Chinese,
Korean names, ticker codes). Posts about none of the ten assets are dropped.
The matching rule is written to ``matched_keyword`` so it can be audited.

Output
------
    data/raw/social_posts.csv
    columns: post_id, ticker, exchange, source, author, text, created_at,
             url, likes, dislikes, replies, matched_keyword
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd

import config

COLUMNS = [
    "post_id", "ticker", "exchange", "source", "author", "text",
    "created_at", "url", "likes", "dislikes", "replies", "matched_keyword",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _date_from() -> str:
    """Absolute date (MM/DD/YY) for LIHKG's ``dateFrom`` field."""
    d = datetime.now(timezone.utc) - timedelta(days=config.SOCIAL_LOOKBACK_DAYS)
    return d.strftime("%m/%d/%y")


def _iso_date_from() -> str:
    """YYYY-MM-DD date for Naver's ``dateFrom`` field."""
    return (datetime.now(timezone.utc) - timedelta(days=config.SOCIAL_LOOKBACK_DAYS)).strftime("%Y-%m-%d")


def match_asset(text: str, exchange: str) -> tuple[str | None, str | None]:
    """Return (ticker, matched_keyword) of the best asset for a post."""
    if not isinstance(text, str) or not text:
        return None, None
    low = text.lower()
    best_ticker, best_kw, best_score = None, None, 0
    for asset in config.ASSETS:
        if asset["exchange"] != exchange:
            continue
        for kw in asset["keywords"]:
            score = low.count(kw.lower())
            if score > best_score:
                best_ticker, best_kw, best_score = asset["ticker"], kw, score
    return best_ticker, best_kw


def _run_actor(actor_id: str, run_input: dict, dry_run: bool, label: str) -> list[dict]:
    """Start one Apify run (or only print the input in dry-run) and return items."""
    print(f"\n[{label}] actor={actor_id}")
    print(json.dumps(run_input, ensure_ascii=False, indent=2))
    if dry_run:
        print(f"[{label}] DRY RUN - not starting the actor (no cost).")
        return []

    from apify_client import ApifyClient

    client = ApifyClient(config.require_apify())
    print(f"[{label}] starting paid run ...")
    run = client.actor(actor_id).call(run_input=run_input, timeout=timedelta(minutes=15))
    if run is None:
        print(f"[{label}] actor returned no run object.")
        return []

    dataset_id = run.default_dataset_id if hasattr(run, "default_dataset_id") else run.get("defaultDatasetId")
    status = run.status if hasattr(run, "status") else run.get("status")
    print(f"[{label}] run status={status} dataset={dataset_id}")
    items = list(client.dataset(dataset_id).iterate_items())
    print(f"[{label}] {len(items)} items")
    return items


# ---------------------------------------------------------------------------
# LIHKG (HKEX)
# ---------------------------------------------------------------------------
def _lihkg_input() -> dict:
    keywords = []
    seen = set()
    for asset in config.hk_stocks():
        for kw in asset["keywords"]:
            if kw.lower() not in seen:
                seen.add(kw.lower())
                keywords.append(kw)
    return {
        "mode": "search",
        "keywords": keywords,
        "maxItems": 200,          # per keyword cap (max 2000)
        "dateFrom": _date_from(),
        "order": "desc_reply_time",
        "aiLabels": False,        # we run our own sentiment model in Phase 4
    }


def scrape_lihkg(dry_run: bool = True) -> pd.DataFrame:
    items = _run_actor(config.APIFY_LIHKG_ACTOR, _lihkg_input(), dry_run, "lihkg")
    rows = []
    for it in items:
        text = (it.get("own_text") or it.get("content") or "")
        title = it.get("title") or ""
        full = f"{title}\n{text}".strip()
        ticker, kw = match_asset(full, "HKEX")
        if not ticker:
            continue
        rows.append({
            "post_id": f"lihkg:{it.get('thread_id', '')}",
            "ticker": ticker,
            "exchange": "HKEX",
            "source": "LIHKG",
            "author": it.get("author"),
            "text": full,
            "created_at": it.get("created_at"),
            "url": it.get("thread_url"),
            "likes": it.get("like_count"),
            "dislikes": it.get("dislike_count"),
            "replies": it.get("reply_count"),
            "matched_keyword": kw,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


# ---------------------------------------------------------------------------
# Naver Finance discussion board (KRX)
# ---------------------------------------------------------------------------
def _naver_input() -> dict:
    return {
        "stocks": [a["code"] for a in config.korean_stocks()],
        "dateFrom": _iso_date_from(),
        "maxResults": 500,        # per stock
    }


def scrape_naver(dry_run: bool = True) -> pd.DataFrame:
    items = _run_actor(config.APIFY_NAVER_ACTOR, _naver_input(), dry_run, "naver")
    rows = []
    for it in items:
        if it.get("type") != "post":
            if it.get("type") == "notice":
                print(f"  naver notice: {it.get('code')} - {it.get('message')}")
            continue
        code = str(it.get("stockCode", ""))
        ticker = next((a["ticker"] for a in config.korean_stocks() if a["code"] == code), None)
        rows.append({
            "post_id": f"naver:{it.get('postId', '')}",
            "ticker": ticker,
            "exchange": "KRX",
            "source": "NaverDiscussion",
            "author": it.get("author"),
            "text": f"{it.get('title') or ''}\n{it.get('text') or ''}".strip(),
            "created_at": it.get("writtenAt"),
            "url": it.get("url"),
            "likes": it.get("likes"),
            "dislikes": it.get("dislikes"),
            "replies": None,
            "matched_keyword": code if it.get("title") else None,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


# ---------------------------------------------------------------------------
# Telegram (optional, both exchanges)
# ---------------------------------------------------------------------------
def _telegram_input(handle: str) -> dict:
    return {
        "telegram_url": handle,
        "download_medias": "text",
        "start_date": f"{config.SOCIAL_LOOKBACK_DAYS} days",
        "max_results": 500,
    }


def scrape_telegram(dry_run: bool = True) -> pd.DataFrame:
    rows = []
    for exchange, channels, env_name in (
        ("HKEX", config.TELEGRAM_HK_CHANNELS, "TELEGRAM_HK_CHANNELS"),
        ("KRX", config.TELEGRAM_KR_CHANNELS, "TELEGRAM_KR_CHANNELS"),
    ):
        if not channels:
            print(f"\n[telegram] no {exchange} channels configured "
                  f"({env_name} empty) - skipping {exchange}.")
            continue
        for handle in channels:
            items = _run_actor(config.APIFY_TELEGRAM_ACTOR,
                               _telegram_input(handle), dry_run, f"telegram/{handle}")
            for it in items:
                if it.get("id") is None:   # not_found row
                    continue
                text = it.get("text") or it.get("message") or ""
                ticker, kw = match_asset(text, exchange)
                if not ticker:
                    continue
                chat = it.get("chat") if isinstance(it.get("chat"), dict) else {}
                rows.append({
                    "post_id": f"tg:{chat.get('username') or handle}:{it.get('id')}",
                    "ticker": ticker,
                    "exchange": exchange,
                    "source": "Telegram",
                    "author": (it.get("sender") or {}).get("username") if isinstance(it.get("sender"), dict) else it.get("sender_name"),
                    "text": text,
                    "created_at": it.get("date") or it.get("date_iso"),
                    "url": it.get("url") or it.get("link"),
                    "likes": None,
                    "dislikes": None,
                    "replies": it.get("replies_count") or it.get("reply_count"),
                    "matched_keyword": kw,
                })
    return pd.DataFrame(rows, columns=COLUMNS)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def collect_all(ctx: dict | None = None) -> pd.DataFrame:
    dry_run = True if ctx is None else bool(ctx.get("dry_run", True))
    frames = [scrape_lihkg(dry_run), scrape_naver(dry_run), scrape_telegram(dry_run)]

    if dry_run:
        print("\n[dry run] social_posts.csv NOT written - pass --no-dry-run to collect.")
        return pd.DataFrame(columns=COLUMNS)

    social = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if social.empty:
        print("\n[social] no posts collected.")
        social.to_csv(config.RAW_SOCIAL_PATH, index=False)
        return social

    before = len(social)
    social = social.drop_duplicates(subset=["post_id", "text"]).reset_index(drop=True)
    print(f"\n[social] {before} posts -> {len(social)} after de-duplication")
    for ex in config.EXCHANGES:
        n = int((social["exchange"] == ex).sum())
        print(f"  {ex}: {n} posts  ({social[social['exchange'] == ex]['source'].value_counts().to_dict()})")

    social.to_csv(config.RAW_SOCIAL_PATH, index=False)
    print(f"[social] wrote {config.RAW_SOCIAL_PATH.relative_to(config.ROOT_DIR)}")
    return social


if __name__ == "__main__":
    collect_all({"dry_run": config.DRY_RUN})
