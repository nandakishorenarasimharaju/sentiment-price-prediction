"""
features.py
===========
Phase 4/5 (alignment) + Phase 5 (feature engineering).

Builds one row per (ticker, trading day) combining:

* price / technical features  (all lagged -> only past information)
* social sentiment            (posts aligned to the next trading session)
* news sentiment              (same alignment rule)

Timestamp alignment (no look-ahead)
-----------------------------------
A post/article published at time ``t`` (localised to the exchange timezone)
only counts for a trading session that *starts after* ``t``. Concretely:

* if there is a trading day ``D`` whose local calendar date equals the post's
  local date -> the post is used for ``D`` **only if** it was published before
  the exchange close (close is deliberately conservative: 16:00 HK, 15:30 KR
  local — both after the real closes, so we never peek into the next session);
* otherwise -> it is used for the next trading day after publication.

Missing ≠ neutral
-----------------
A stock/day with no posts gets ``social_missing = 1`` and ``social_sentiment``
= NaN (not 0). Models impute explicitly and the report shows coverage.

Outputs
-------
    data/processed/daily_features.csv
"""
from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

import config

# Conservative "post is in time for today's session" cut-offs (exchange local).
SESSION_CLOSE = {"HKEX": time(16, 0), "KRX": time(15, 30)}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_local(series: pd.Series, tz: str) -> pd.Series:
    """Parse mixed ISO timestamps and convert to the exchange timezone."""
    dt = pd.to_datetime(series, utc=True, errors="coerce", format="ISO8601")
    return dt.dt.tz_convert(tz)


def _assign_session(published_local: pd.Series, exchange: str,
                    trading_days: list[pd.Timestamp]) -> pd.Series:
    """
    Map published-local timestamps to the trading session that can use them.
    Returns absolute-date Timestamps (naive) of the assigned session.
    """
    days = pd.DatetimeIndex(sorted(trading_days))
    if len(days) == 0:
        return pd.Series(pd.NaT, index=published_local.index)

    naive = published_local.dt.tz_localize(None) if published_local.dt.tz is not None \
        else published_local
    local_date = naive.dt.normalize()
    local_time = naive.dt.time

    cutoff = SESSION_CLOSE.get(exchange, time(16, 0))
    before_close = pd.Series(
        [t <= cutoff if pd.notna(t) else False for t in local_time],
        index=published_local.index,
    )

    # session = local date if it is a trading day AND post came before close,
    # otherwise the first trading day strictly after the local date.
    same_day_ok = before_close & local_date.isin(days)
    next_day = days.searchsorted(local_date, side="right")
    next_day_dates = pd.Series(
        [days[i] if i < len(days) else pd.NaT for i in next_day],
        index=published_local.index,
    )
    return local_date.where(same_day_ok, next_day_dates)


def _sentiment_features(frame: pd.DataFrame, prefix: str, tz_map: dict,
                        trading_days_map: dict) -> pd.DataFrame:
    """Aggregate scored posts/articles to (ticker, session) sentiment features."""
    cols = ["ticker", "session", f"{prefix}_sentiment", f"{prefix}_volume",
            f"{prefix}_pos", f"{prefix}_neg", f"{prefix}_missing"]
    if frame is None or frame.empty or "sentiment" not in frame.columns:
        return pd.DataFrame(columns=cols)

    df = frame.copy()
    ts_col = "created_at" if prefix == "social" else "published_at"
    df = df[df["ticker"].notna()].copy()

    # timestamps are in the exchange's own zone already (HK posts / KR posts);
    # news are global -> localise per exchange
    tz = df["exchange"].map(tz_map)
    local = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    for tzname in tz.dropna().unique():
        mask = tz == tzname
        local[mask] = _to_local(df.loc[mask, ts_col], tzname)

    session = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for ex in df["exchange"].dropna().unique():
        mask = df["exchange"] == ex
        session[mask] = _assign_session(
            local[mask], ex, trading_days_map.get(ex, [])
        )
    df["session"] = session
    df = df[df["session"].notna()]

    df["pos"] = (df["sentiment"] > 0.15).astype(float)
    df["neg"] = (df["sentiment"] < -0.15).astype(float)

    agg = df.groupby(["ticker", "session"]).agg(
        sentiment=("sentiment", "mean"),
        volume=("sentiment", "size"),
        pos=("pos", "mean"),
        neg=("neg", "mean"),
    ).reset_index()
    agg = agg.rename(columns=lambda c: f"{prefix}_{c}" if c not in ("ticker", "session") else c)
    agg[f"{prefix}_missing"] = 0
    return agg[cols]


# ---------------------------------------------------------------------------
# Technical indicators
# ---------------------------------------------------------------------------
def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _tech_features(px: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker technical features. Everything here uses data up to day t."""
    px = px.sort_values("date").copy()
    c = px["close"].astype(float)
    v = px["volume"].astype(float) if "volume" in px else pd.Series(np.nan, index=px.index)

    px["ret_1d"] = c.pct_change(1)
    px["log_ret_1d"] = np.log(c / c.shift(1))
    px["sma_5"] = c.rolling(5).mean()
    px["sma_10"] = c.rolling(10).mean()
    px["sma_20"] = c.rolling(20).mean()
    px["close_over_sma5"] = c / px["sma_5"] - 1
    px["close_over_sma20"] = c / px["sma_20"] - 1
    px["vol_5d"] = px["ret_1d"].rolling(5).std()
    px["vol_20d"] = px["ret_1d"].rolling(20).std()

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    px["macd"] = macd / c
    px["macd_signal"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c

    px["rsi_14"] = _rsi(c, 14)
    px["mom_5d"] = c.pct_change(5)
    px["mom_20d"] = c.pct_change(20)
    px["range_pct"] = (px["high"] - px["low"]) / c
    px["volume_ratio"] = v / v.rolling(20).mean()
    return px


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------
def build_daily_features() -> pd.DataFrame:
    if not config.RAW_PRICES_PATH.exists():
        print("[features] prices.csv not found - run `python main.py prices` first.")
        return pd.DataFrame()

    prices = pd.read_csv(config.RAW_PRICES_PATH, parse_dates=["date"])
    prices = prices.dropna(subset=["date", "close"])
    tz_map = {a["exchange"]: a["tz"] for a in config.ASSETS}
    trading_days_map = {
        ex: sorted(g["date"].unique()) for ex, g in prices.groupby("exchange")
    }

    # --- technicals per ticker ------------------------------------------------
    tech = pd.concat(
        [_tech_features(g) for _, g in prices.groupby("ticker")],
        ignore_index=True,
    )
    tech["date"] = pd.to_datetime(tech["date"]).dt.normalize()

    base = tech[[
        "date", "ticker", "exchange", "currency", "close", "volume",
        "ret_1d", "log_ret_1d", "sma_5", "close_over_sma5", "close_over_sma20",
        "vol_5d", "vol_20d", "macd", "macd_signal", "rsi_14", "mom_5d", "mom_20d",
        "range_pct", "volume_ratio",
    ]].rename(columns={"date": "session"})

    # --- sentiment features ---------------------------------------------------
    social = pd.DataFrame()
    if config.SENTIMENT_SOCIAL_PATH.exists():
        social = pd.read_csv(config.SENTIMENT_SOCIAL_PATH)
    else:
        print("[features] social_with_sentiment.csv missing - social features = missing.")

    news = pd.DataFrame()
    if config.SENTIMENT_NEWS_PATH.exists():
        news = pd.read_csv(config.SENTIMENT_NEWS_PATH)
    else:
        print("[features] news_with_sentiment.csv missing - news features = missing.")

    social_feats = _sentiment_features(social, "social", tz_map, trading_days_map)
    news_feats = _sentiment_features(news, "news", tz_map, trading_days_map)

    feats = base.merge(social_feats, on=["ticker", "session"], how="left")
    feats = feats.merge(news_feats, on=["ticker", "session"], how="left")

    for p in ("social", "news"):
        if f"{p}_missing" not in feats:
            feats[f"{p}_missing"] = 1
        feats[f"{p}_missing"] = feats[f"{p}_missing"].fillna(1).astype(int)
        feats[f"{p}_volume"] = feats[f"{p}_volume"].fillna(0).astype(int)
        for c in (f"{p}_pos", f"{p}_neg"):
            if c not in feats:
                feats[c] = np.nan

    # sentiment momentum: change vs. previous available session (no fill forward)
    for p in ("social", "news"):
        col = f"{p}_sentiment"
        feats[f"{p}_sentiment_chg"] = feats.groupby("ticker")[col].diff()

    # --- targets --------------------------------------------------------------
    feats = feats.sort_values(["ticker", "session"]).reset_index(drop=True)
    g = feats.groupby("ticker", group_keys=False)
    feats["close_today"] = feats["close"]
    feats["next_close"] = g["close"].shift(-1)          # target (next trading day)
    feats["target_ret"] = feats["next_close"] / feats["close"] - 1
    feats["target_up"] = (feats["target_ret"] > 0).astype(float)
    feats.loc[feats["next_close"].isna(), "target_up"] = np.nan

    # --- train / test split markers ------------------------------------------
    HOLDOUT_DAYS = 10
    feats["is_holdout"] = False
    for _, idx in g.indices.items():
        if len(idx):
            feats.loc[sorted(idx)[-HOLDOUT_DAYS:], "is_holdout"] = True

    feats.to_csv(config.DAILY_FEATURES_PATH, index=False)

    covered = feats[feats["session"] >= feats["session"].max() - pd.Timedelta(days=config.SOCIAL_LOOKBACK_DAYS)]
    print(f"[features] wrote {len(feats)} rows -> "
          f"{config.DAILY_FEATURES_PATH.relative_to(config.ROOT_DIR)}")
    print(f"[features] window: {feats['session'].min().date()} -> {feats['session'].max().date()}")
    cov_s = 1 - covered["social_missing"].mean()
    cov_n = 1 - covered["news_missing"].mean()
    print(f"[features] sentiment coverage in last {config.SOCIAL_LOOKBACK_DAYS} days: "
          f"social {cov_s:.0%}, news {cov_n:.0%}")
    return feats


if __name__ == "__main__":
    build_daily_features()
