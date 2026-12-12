"""
scripts/harvest_runs.py
=======================
Recover items from Apify actor runs that already exist on the account (and are
therefore already paid for) and write data/raw/social_posts.csv.

Why this exists
---------------
Apify's FREE plan has a $5 / month usage cap. A first live LIHKG run (23
keyword searches) plus a first Naver run (5 boards x 500 posts) used it up
before the scraper could download the results. The runs themselves SUCCEEDED,
so their datasets are still readable for 7 days — this script turns them into
the normalised CSV without spending anything.

Usage
-----
    python scripts/harvest_runs.py            # uses the 2 most recent runs
    python scripts/harvest_runs.py <runId>... # explicit runs

The same normalisation helpers as scraper.py are reused, so the output schema
is identical to a fresh `python main.py social --no-dry-run`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import scraper  # noqa: E402

API = "https://api.apify.com/v2"

NAVER_ACTOR_ID = "xXFbG2oX6UpaPtcTC"
LIHKG_ACTOR_ID = "PJDFRxJdpPknN9nYn"


def _get(path: str, **params):
    params["token"] = config.require_apify()
    r = requests.get(f"{API}/{path}", params=params, timeout=120)
    r.raise_for_status()
    return r.json()["data"]


def list_runs(limit: int = 20) -> list[dict]:
    return _get("actor-runs", limit=limit, desc="true")["items"]


def dataset_items(dataset_id: str) -> list[dict]:
    params = {"token": config.require_apify(), "clean": "true"}
    r = requests.get(f"{API}/datasets/{dataset_id}/items", params=params, timeout=120)
    r.raise_for_status()
    return r.json()  # dataset items are returned as a plain JSON array


def naver_rows(items: list[dict]) -> pd.DataFrame:
    rows = []
    for it in items:
        if it.get("type") != "post":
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
            "matched_keyword": code,
        })
    return pd.DataFrame(rows, columns=scraper.COLUMNS)


def lihkg_rows(items: list[dict]) -> pd.DataFrame:
    # search results are thread listings (content/own_text are null); this also
    # drops any ReplyRow (which has reply_id instead of thread_id)
    rows = []
    for it in items:
        if "thread_id" not in it or "reply_id" in it:
            continue
        text = (it.get("own_text") or it.get("content") or "")
        full = f"{it.get('title') or ''}\n{text}".strip()
        ticker, kw = scraper.match_asset(full, "HKEX")
        if not ticker:
            continue
        rows.append({
            "post_id": f"lihkg:{it.get('thread_id')}",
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
    return pd.DataFrame(rows, columns=scraper.COLUMNS)


def harvest(run_ids: list[str] | None = None) -> pd.DataFrame:
    runs = list_runs()
    if run_ids:
        runs = [r for r in runs if r["id"] in run_ids]
    else:
        runs = [r for r in runs if r["actId"] in (NAVER_ACTOR_ID, LIHKG_ACTOR_ID)]

    frames = []
    for run in runs:
        label = "naver" if run["actId"] == NAVER_ACTOR_ID else "lihkg"
        ds = run.get("defaultDatasetId")
        if run.get("status") != "SUCCEEDED" or not ds:
            print(f"skip run {run['id']} ({label}): status={run.get('status')}")
            continue
        items = dataset_items(ds)
        frame = naver_rows(items) if label == "naver" else lihkg_rows(items)
        print(f"{label:<6} run {run['id']} started {run.get('startedAt')}: "
              f"{len(items)} items -> {len(frame)} matched posts")
        frames.append(frame)

    if not frames:
        print("no usable runs found")
        return pd.DataFrame(columns=scraper.COLUMNS)

    social = pd.concat(frames, ignore_index=True)
    social = social[social["ticker"].notna()].reset_index(drop=True)
    social = social.drop_duplicates(subset=["post_id", "text"]).reset_index(drop=True)

    # keep timestamps as scraped; leave as ISO strings like the live scraper
    social.to_csv(config.RAW_SOCIAL_PATH, index=False)
    print(f"\n[social] {len(social)} posts -> "
          f"{config.RAW_SOCIAL_PATH.relative_to(config.ROOT_DIR)}")
    for ex in config.EXCHANGES:
        sub = social[social["exchange"] == ex]
        print(f"  {ex}: {len(sub)} posts  {sub['source'].value_counts().to_dict()}")
        print(f"        per ticker: {sub['ticker'].value_counts().to_dict()}")
    return social


if __name__ == "__main__":
    harvest(sys.argv[1:] or None)
