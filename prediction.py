"""
prediction.py
=============
Phase 5: models, walk-forward validation, evaluation and the per-stock report.

Three models are compared for every stock:

1. ``naive``               — tomorrow's close = today's close (sanity baseline)
2. ``market_only``         — linear regression on price/technical features
3. ``sentiment_enhanced``  — the same model plus social + news sentiment features

Outputs are clipped to ``MAX_ABS_RETURN`` — a next-day close move beyond ±50% is
not a forecast, it is a model extrapolating on a volatile day.

Validation
----------
* Chronological only — rows are never shuffled.
* Walk-forward (expanding window): train on everything up to step *t*, predict
  the following block, move forward, repeat.
* The last ``HOLDOUT_DAYS`` sessions of every stock are held out for the
  reported test metrics; the walk-forward predictions on those rows are used.

Metrics
-------
MAE, RMSE (in the stock's own currency), MAPE and directional accuracy of the
next-day close, each compared against the naive baseline.

Outputs
-------
    data/results/predictions.csv    per-row predictions (all models)
    data/results/evaluation.csv     per-ticker metrics
    data/results/final_report.csv   per-stock summary (the "export" deliverable)
    data/results/next_session_forecast.csv  live forecast for the next session
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config

HOLDOUT_DAYS = 10
MIN_TRAIN = 60
REFIT_EVERY = 10
# Overall model instability on a noisy series gets clipped to ±50%; a per-stock
# clip (applied in _save_next_session_forecast) is tighter still.
MAX_ABS_RETURN = 0.5
# A sentiment column needs at least this many observed values in a training
# window before the model is allowed to use it (see _usable_features).
MIN_SENTIMENT_OBS = 20
# `target_ret` is a fractional next-day return (≈ ±5%). A single sentiment
# column could otherwise pin the target on one volatile day and extrapolate
# −1200% on the next; the bound makes 1σ ≈ a realistic daily move.
TARGET_RET_CLIP = 0.10
_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)

MARKET_FEATURES = [
    "ret_1d", "log_ret_1d", "close_over_sma5", "close_over_sma20",
    "vol_5d", "vol_20d", "macd", "macd_signal", "rsi_14",
    "mom_5d", "mom_20d", "range_pct", "volume_ratio",
]
SENTIMENT_FEATURES = [
    "social_sentiment", "social_volume", "social_pos", "social_neg",
    "social_sentiment_chg", "social_missing",
    "news_sentiment", "news_volume", "news_pos", "news_neg",
    "news_sentiment_chg", "news_missing",
]


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def _make_model():
    """Ridge regression on standardised features (small n -> linear stability)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), RidgeCV(alphas=_ALPHAS))


def _clip_return(ret) -> float:
    """Keep a predicted return inside ±MAX_ABS_RETURN (safety net only)."""
    if ret is None or (isinstance(ret, float) and np.isnan(ret)):
        return np.nan
    return float(np.clip(ret, -MAX_ABS_RETURN, MAX_ABS_RETURN))


def _usable_features(train: pd.DataFrame, features: list[str],
                     min_obs: int = MIN_SENTIMENT_OBS) -> list[str]:
    """Drop sentiment columns that are too sparse in this training window.

    A sentiment column with only a handful of observations gets imputed to a
    near-constant column; its standard deviation collapses and a single
    non-median test value produces a huge z-score (we saw a −1272% forecast
    from one news article). Such a column carries no learnable signal, so it is
    excluded rather than allowed to dominate the model.
    """
    keep = []
    for c in features:
        if c not in train.columns:
            continue
        if c in SENTIMENT_FEATURES:
            if train[c].notna().sum() < min_obs:
                continue
        keep.append(c)
    return keep


def _impute(tr: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Training-window medians used to fill missing values (0 if all-NaN)."""
    return tr[cols].median(numeric_only=True).fillna(0.0)


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Fit on `train`, predict `target_ret` for `test`. Returns fractional returns.

    The train rows are restricted to sessions where at least one of the
    requested sentiment features was actually observed (otherwise the model
    would only ever see `missing = 1` and could never use sentiment). Test rows
    keep missing values -> imputed with the training median.
    """
    cols = _usable_features(train, features)
    tr = train.dropna(subset=["target_ret"]).copy()
    sent_cols = [c for c in cols if c in SENTIMENT_FEATURES and not c.endswith("_missing")]
    if sent_cols:
        observed = tr[sent_cols].notna().any(axis=1)
        if observed.sum() >= 30:
            tr = tr[observed]
    if len(tr) < 20 or len(test) == 0:
        return np.full(len(test), np.nan)

    medians = _impute(tr, cols)
    y = tr["target_ret"].clip(-TARGET_RET_CLIP, TARGET_RET_CLIP)
    model = _make_model()
    try:
        model.fit(tr[cols].fillna(medians), y)
    except ValueError as exc:
        # e.g. a market feature that is constant/undefined this early (RSI with
        # no losing days -> NaN). Never let one bad window kill the whole run.
        print(f"[predict] WARNING: skipped model window ({exc.__class__.__name__}: {exc})")
        return np.full(len(test), np.nan)
    pred = model.predict(test[cols].fillna(medians))
    return np.asarray(pred, dtype=float)


# ---------------------------------------------------------------------------
# Walk-forward evaluation for one ticker
# ---------------------------------------------------------------------------
def evaluate_ticker(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.sort_values("session").reset_index(drop=True)
    n = len(df)
    if n < MIN_TRAIN + HOLDOUT_DAYS:
        return pd.DataFrame(), {}

    features_mkt = MARKET_FEATURES
    features_sent = MARKET_FEATURES + SENTIMENT_FEATURES

    rows = []
    i = MIN_TRAIN
    while i < n:
        end = min(i + REFIT_EVERY, n)
        train = df.iloc[:i]
        test = df.iloc[i:end]
        pred_mkt = _fit_predict(train, test, features_mkt)
        pred_sent = _fit_predict(train, test, features_sent)

        for k, (_, r) in enumerate(test.iterrows()):
            if pd.isna(r["next_close"]):
                continue
            rows.append({
                "session": r["session"],
                "ticker": r["ticker"],
                "exchange": r["exchange"],
                "close_today": r["close"],
                "actual_next_close": r["next_close"],
                "pred_naive": r["close"],
                "pred_market_only": r["close"] * (1 + _clip_return(pred_mkt[k])),
                "pred_sentiment": r["close"] * (1 + _clip_return(pred_sent[k])),
                "social_sentiment": r.get("social_sentiment", np.nan),
                "news_sentiment": r.get("news_sentiment", np.nan),
                "social_volume": r.get("social_volume", 0),
                "is_holdout": bool(r["is_holdout"]),
            })
        i = end

    preds = pd.DataFrame(rows)
    if preds.empty:
        return preds, {}
    return preds, {}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _metrics(actual: pd.Series, pred: pd.Series, close_today: pd.Series) -> dict:
    mask = actual.notna() & pred.notna() & close_today.notna()
    a, p, c = actual[mask], pred[mask], close_today[mask]
    if len(a) == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "mape": np.nan, "dir_acc": np.nan}
    err = p - a
    # direction only makes sense when the model actually predicts a move;
    # a flat prediction (naive baseline) predicts "no change" (up = 0.5 at
    # chance level) rather than being scored as "down" on every row.
    move = np.sign(p - c)
    act_move = np.sign(a - c)
    hit = np.where(move == 0, 0.5, (move == act_move).astype(float))
    return {
        "n": int(len(a)),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mape": float((np.abs(err) / a).mean() * 100),
        "dir_acc": float(hit.mean()),
    }


def _ticker_eval(preds: pd.DataFrame) -> pd.DataFrame:
    out = []
    for ticker, g in preds.groupby("ticker"):
        test = g[g["is_holdout"]] if g["is_holdout"].any() else g
        rec = {"ticker": ticker, "exchange": test["exchange"].iloc[0],
               "test_rows": len(test),
               "test_from": pd.to_datetime(test["session"]).min().date().isoformat(),
               "test_to": pd.to_datetime(test["session"]).max().date().isoformat()}
        for model, col in (("naive", "pred_naive"),
                           ("market_only", "pred_market_only"),
                           ("sentiment_enhanced", "pred_sentiment")):
            m = _metrics(test["actual_next_close"], test[col], test["close_today"])
            rec.update({f"{model}_{k}": v for k, v in m.items() if k != "n"})
            rec[f"{model}_n"] = m["n"]
        out.append(rec)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def run_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not config.DAILY_FEATURES_PATH.exists():
        print("[predict] daily_features.csv not found - run `python main.py features` first.")
        return pd.DataFrame(), pd.DataFrame()

    feats = pd.read_csv(config.DAILY_FEATURES_PATH, parse_dates=["session"])
    print(f"[predict] {len(feats)} rows, {feats['ticker'].nunique()} tickers, "
          f"holdout = last {HOLDOUT_DAYS} sessions per ticker")

    frames = []
    for ticker, g in feats.groupby("ticker"):
        preds, _ = evaluate_ticker(g)
        if not preds.empty:
            frames.append(preds)
    if not frames:
        print("[predict] not enough history to train (need >= "
              f"{MIN_TRAIN + HOLDOUT_DAYS} sessions per ticker).")
        return pd.DataFrame(), pd.DataFrame()

    all_preds = pd.concat(frames, ignore_index=True).sort_values(["ticker", "session"])
    all_preds.to_csv(config.PREDICTIONS_PATH, index=False)
    print(f"[predict] wrote {config.PREDICTIONS_PATH.relative_to(config.ROOT_DIR)}")

    evaluation = _ticker_eval(all_preds)
    evaluation.to_csv(config.EVALUATION_PATH, index=False)
    print(f"[predict] wrote {config.EVALUATION_PATH.relative_to(config.ROOT_DIR)}")

    _print_eval(evaluation)
    _save_next_session_forecast(feats)
    return all_preds, evaluation


def _print_eval(ev: pd.DataFrame) -> None:
    if ev.empty:
        return
    cols = ["ticker", "market_only_mae", "sentiment_enhanced_mae",
            "naive_mae", "market_only_dir_acc", "sentiment_enhanced_dir_acc",
            "naive_dir_acc"]
    cols = [c for c in cols if c in ev.columns]
    print("\n[predict] holdout metrics (MAE in local currency, dir_acc = next-day "
          "direction accuracy)")
    print(ev[cols].round(4).to_string(index=False))

    def _mean(c):
        return ev[c].mean() if c in ev.columns else np.nan

    print(f"\n[predict] average over {len(ev)} stocks:")
    for m in ("naive", "market_only", "sentiment_enhanced"):
        print(f"  {m:<20} MAE={_mean(m + '_mae'):>10.4f}  "
              f"RMSE={_mean(m + '_rmse'):>10.4f}  "
              f"MAPE={_mean(m + '_mape'):>7.2f}%  "
              f"dir_acc={_mean(m + '_dir_acc'):>6.1%}")

    if "sentiment_enhanced_mae" in ev and "market_only_mae" in ev:
        delta = (ev["sentiment_enhanced_mae"] - ev["market_only_mae"]).mean()
        better = int((ev["sentiment_enhanced_mae"] < ev["market_only_mae"]).sum())
        verdict = "improves" if delta < 0 else "does not improve"
        print(f"\n[predict] sentiment {verdict} MAE vs market-only on "
              f"{better}/{len(ev)} stocks (avg delta {delta:+.4f}). "
              f"Experimental: sentiment history is only ~{config.SOCIAL_LOOKBACK_DAYS} days.")


def _save_next_session_forecast(feats: pd.DataFrame) -> None:
    """
    Forecast the session *after* the last price date using the most recent
    sentiment that has not yet been consumed by a trading session.
    """
    if not config.RAW_PRICES_PATH.exists():
        return
    rows = []
    for asset in config.ASSETS:
        t = asset["ticker"]
        g = feats[feats["ticker"] == t].sort_values("session")
        if g.empty:
            continue
        last = g.iloc[-1]
        train = g.dropna(subset=["target_ret"]).copy()
        cols = _usable_features(train, MARKET_FEATURES + SENTIMENT_FEATURES)
        sent_cols = [c for c in cols if c in SENTIMENT_FEATURES and not c.endswith("_missing")]
        observed = train[sent_cols].notna().any(axis=1)
        if observed.sum() >= 30:
            train = train[observed]
        if len(train) < MIN_TRAIN:
            continue
        medians = _impute(train, cols)
        y = train["target_ret"].clip(-TARGET_RET_CLIP, TARGET_RET_CLIP)
        model = _make_model()
        try:
            model.fit(train[cols].fillna(medians), y)
        except ValueError as exc:
            print(f"[predict] {t}: no next-session forecast ({exc.__class__.__name__})")
            continue
        x = last[cols].to_frame().T.fillna(medians)
        pred_ret = _clip_return(float(model.predict(x)[0]))
        # Per-stock safety bound: never forecast outside the stock's own
        # historically observed next-day moves (with a little headroom).
        lo = min(train["target_ret"].min(), -0.02) - 0.05
        hi = max(train["target_ret"].max(), 0.02) + 0.05
        pred_ret = float(np.clip(pred_ret, lo, hi))
        rows.append({
            "ticker": t,
            "exchange": asset["exchange"],
            "currency": asset["currency"],
            "as_of_session": pd.to_datetime(last["session"]).date().isoformat(),
            "last_close": float(last["close"]),
            "predicted_return": pred_ret,
            "predicted_next_close": float(last["close"]) * (1 + pred_ret),
            "predicted_direction": "up" if pred_ret > 0 else "down",
            "social_sentiment": last.get("social_sentiment", np.nan),
            "news_sentiment": last.get("news_sentiment", np.nan),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    if rows:
        path = config.RESULTS_DIR / "next_session_forecast.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"[predict] wrote {path.relative_to(config.ROOT_DIR)}")


# ---------------------------------------------------------------------------
# Final report (export deliverable)
# ---------------------------------------------------------------------------
def build_final_report() -> pd.DataFrame:
    if not config.EVALUATION_PATH.exists():
        print("[report] evaluation.csv not found - run `python main.py predict` first.")
        return pd.DataFrame()

    ev = pd.read_csv(config.EVALUATION_PATH)
    feats = pd.read_csv(config.DAILY_FEATURES_PATH, parse_dates=["session"]) \
        if config.DAILY_FEATURES_PATH.exists() else pd.DataFrame()

    # sentiment coverage over the collected window (honest data-quality metric)
    coverage = {}
    if not feats.empty:
        recent = feats[feats["session"] >= feats["session"].max() - pd.Timedelta(days=config.SOCIAL_LOOKBACK_DAYS)]
        for t, g in recent.groupby("ticker"):
            coverage[t] = {
                "social_coverage": float(1 - g["social_missing"].mean()),
                "news_coverage": float(1 - g["news_missing"].mean()),
            }

    forecast = pd.DataFrame()
    fpath = config.RESULTS_DIR / "next_session_forecast.csv"
    if fpath.exists():
        forecast = pd.read_csv(fpath)

    report = ev.copy()
    report["name"] = report["ticker"].map(lambda t: config.ASSET_BY_TICKER[t]["name_en"])
    report["currency"] = report["ticker"].map(lambda t: config.ASSET_BY_TICKER[t]["currency"])
    report["social_coverage"] = report["ticker"].map(lambda t: coverage.get(t, {}).get("social_coverage", np.nan))
    report["news_coverage"] = report["ticker"].map(lambda t: coverage.get(t, {}).get("news_coverage", np.nan))

    if not forecast.empty:
        f = forecast.set_index("ticker")
        report["predicted_direction"] = report["ticker"].map(f["predicted_direction"])
        report["predicted_return"] = report["ticker"].map(f["predicted_return"])
        report["predicted_next_close"] = report["ticker"].map(f["predicted_next_close"])
        report["last_close"] = report["ticker"].map(f["last_close"])

    best = report.apply(
        lambda r: min(
            [("market_only", r["market_only_mae"]),
             ("sentiment_enhanced", r["sentiment_enhanced_mae"])],
            key=lambda kv: kv[1] if pd.notna(kv[1]) else np.inf,
        )[0],
        axis=1,
    )
    report["best_model"] = best
    report["sentiment_helps"] = (
        report["sentiment_enhanced_mae"].notna()
        & report["market_only_mae"].notna()
        & (report["sentiment_enhanced_mae"] < report["market_only_mae"])
    )

    report = report.sort_values("ticker").reset_index(drop=True)
    report.to_csv(config.REPORT_PATH, index=False)
    print(f"[report] wrote {config.REPORT_PATH.relative_to(config.ROOT_DIR)} "
          f"({len(report)} stocks)")
    print(report[["ticker", "name", "best_model", "market_only_mae",
                  "sentiment_enhanced_mae", "sentiment_helps",
                  "predicted_direction", "social_coverage"]].round(4).to_string(index=False))
    return report


if __name__ == "__main__":
    run_all()
    build_final_report()
