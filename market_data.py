"""
market_data.py
==============
Phase 2: download daily OHLCV history for the 10 assets with yfinance.

Output
------
    data/raw/prices.csv

Columns: date, ticker, exchange, currency, open, high, low, close, adj_close, volume

Notes
-----
* One download per ticker so a single failing symbol does not sink the batch.
* Already-downloaded data is cached per ticker under data/cache/prices/.
* Dates are stored as the exchange's local trading date (naive YYYY-MM-DD),
  which is what features.py aligns news/social timestamps against.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import config

CACHE = config.CACHE_DIR / "prices"

_VALUE_COLS = ["open", "high", "low", "close", "adj_close", "volume"]


def _flatten(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalise yfinance output (single or multi-level columns) to a flat frame."""
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        # yfinance may return (Price, Ticker) columns even for one ticker
        df.columns = [str(c[0]) for c in df.columns]

    df = df.rename(columns={c: c.lower().replace(" ", "_") for c in df.columns})
    if "adj_close" not in df.columns and "close" in df.columns:
        df["adj_close"] = df["close"]

    keep = [c for c in _VALUE_COLS if c in df.columns]
    df = df[keep].copy()

    idx = pd.to_datetime(df.index)
    # Exchange-local date; drop tz if yfinance returned one
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "date"

    df = df.reset_index()
    df["ticker"] = ticker
    return df


def fetch_one(ticker: str, period: str | None = None, force: bool = False) -> pd.DataFrame:
    cache_path = CACHE / f"{ticker.replace('/', '_')}.csv"
    newest_cached = pd.to_datetime(pd.read_csv(cache_path)["date"]).max() if cache_path.exists() else None
    if cache_path.exists() and not force and newest_cached is not None:
        age_days = (pd.Timestamp.utcnow().normalize().tz_localize(None) - newest_cached).days
        if age_days <= 1:
            return pd.read_csv(cache_path, parse_dates=["date"])

    import yfinance as yf

    period = period or config.PRICE_HISTORY_PERIOD
    raw = yf.download(
        ticker, period=period, interval="1d",
        auto_adjust=False, progress=False, threads=False,
    )
    flat = _flatten(raw, ticker)
    if flat.empty:
        return flat

    flat["date"] = pd.to_datetime(flat["date"]).dt.strftime("%Y-%m-%d")
    CACHE.mkdir(parents=True, exist_ok=True)
    flat.to_csv(cache_path, index=False)
    return pd.read_csv(cache_path)


def fetch_all_prices(force: bool = False) -> pd.DataFrame:
    print(f"[prices] downloading {len(config.ASSETS)} tickers "
          f"(period={config.PRICE_HISTORY_PERIOD}) with yfinance ...")
    frames = []
    failed = []
    for asset in config.ASSETS:
        t = asset["ticker"]
        try:
            df = fetch_one(t, force=force)
        except Exception as exc:
            print(f"  ! {t:<11} FAILED: {exc}")
            failed.append(t)
            continue
        if df.empty:
            print(f"  ! {t:<11} no rows returned")
            failed.append(t)
            continue
        df["exchange"] = asset["exchange"]
        df["currency"] = asset["currency"]
        frames.append(df)
        print(f"  + {t:<11} {len(df):>4} rows  "
              f"{df['date'].min()} -> {df['date'].max()}")

    if not frames:
        print("[prices] nothing downloaded - check your network / tickers.")
        return pd.DataFrame()

    prices = pd.concat(frames, ignore_index=True)
    cols = ["date", "ticker", "exchange", "currency",
            "open", "high", "low", "close", "adj_close", "volume"]
    prices = prices[[c for c in cols if c in prices.columns]]
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    prices.to_csv(config.RAW_PRICES_PATH, index=False)

    print(f"[prices] wrote {len(prices)} rows -> "
          f"{config.RAW_PRICES_PATH.relative_to(config.ROOT_DIR)}")
    if failed:
        print(f"[prices] WARNING: missing tickers: {', '.join(failed)}")
    return prices


def load_prices() -> pd.DataFrame:
    path: Path = config.RAW_PRICES_PATH
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["date"])


if __name__ == "__main__":
    fetch_all_prices()
