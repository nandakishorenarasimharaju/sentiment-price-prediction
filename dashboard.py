"""
dashboard.py
============
Phase 6: Streamlit + Plotly dashboard for the Sentiment-Based Stock Prediction
Agent (HKEX + KRX).

Run it with either

    python main.py dashboard
    streamlit run dashboard.py

The dashboard is read-only: it never calls Apify / Exa / yfinance. Every panel
reads one of the CSVs the pipeline already wrote under ``data/`` and shows a
clear "run stage X first" message when a file is missing, so a partially built
pipeline still opens fine.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Stock Sentiment Agent | HKEX + KRX",
    page_icon="📈",
    layout="wide",
)

SENTIMENT_COLORS = {"Positive": "#16a34a", "Neutral": "#9ca3af", "Negative": "#dc2626"}
MODEL_LABELS = {
    "naive": "Naive (tomorrow = today)",
    "market_only": "Market only",
    "sentiment_enhanced": "Market + sentiment",
}
# fixed colours so every chart/legend uses the same mapping
MODEL_COLORS = {
    "naive": "#9ca3af", "market_only": "#93c5fd", "sentiment_enhanced": "#1d4ed8",
    MODEL_LABELS["naive"]: "#9ca3af",
    MODEL_LABELS["market_only"]: "#93c5fd",
    MODEL_LABELS["sentiment_enhanced"]: "#1d4ed8",
}


# ---------------------------------------------------------------------------
# Data loading (cached on file mtime so a re-run of the pipeline refreshes)
# ---------------------------------------------------------------------------
def _mtime(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _load(path_str: str, _mtime: float, parse_dates: tuple[str, ...] = ()) -> pd.DataFrame:
    """Load a CSV. ``_mtime`` only participates in the cache key (changes -> reload)."""
    try:
        df = pd.read_csv(path_str, parse_dates=list(parse_dates) or None)
    except (FileNotFoundError, pd.errors.EmptyDataError, OSError):
        return pd.DataFrame()
    return df


def load(path, parse_dates: tuple[str, ...] = ()) -> pd.DataFrame:
    return _load(str(path), _mtime(path), parse_dates)


def _missing(stage: str) -> None:
    st.info(f"No data yet — run `python main.py {stage}` first.")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _fmt_currency(value: float, currency: str) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:,.2f} {currency}"


def _ticker_label(ticker: str) -> str:
    asset = config.ASSET_BY_TICKER.get(ticker, {})
    return f"{ticker} — {asset.get('name_en', '?')}"


def _style_sentiment(frame: pd.DataFrame, col: str = "sentiment_label"):
    def color(v):
        return f"color: {SENTIMENT_COLORS.get(v, '#111')}; font-weight: 600"
    return frame.style.map(color, subset=[col]) if col in frame.columns else frame.style


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("📈 Sentiment Stock Agent")
st.sidebar.caption("HKEX + KRX · research prototype, not investment advice")

if st.sidebar.button("↻ Reload data", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

forecast = load(config.RESULTS_DIR / "next_session_forecast.csv", ("generated_at",))
evaluation = load(config.EVALUATION_PATH)
features = load(config.DAILY_FEATURES_PATH, ("session",))
social = load(config.SENTIMENT_SOCIAL_PATH, ("created_at",))
news = load(config.SENTIMENT_NEWS_PATH, ("published_at",))

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")

exchanges = [e for e in config.EXCHANGES
             if not features.empty and e in set(features["exchange"].dropna())]
exchange_sel = st.sidebar.multiselect("Exchange", exchanges or config.EXCHANGES,
                                      default=exchanges or config.EXCHANGES)

all_tickers = [t for t in config.TICKERS
               if features.empty or t in set(features["ticker"].dropna())]
ticker_sel = st.sidebar.multiselect(
    "Tickers", all_tickers, default=all_tickers,
    format_func=_ticker_label,
)

if not features.empty and not ticker_sel:
    st.sidebar.warning("Pick at least one ticker to see charts.")
if not features.empty and exchange_sel:
    ticker_sel = [t for t in ticker_sel
                  if config.ASSET_BY_TICKER[t]["exchange"] in exchange_sel]

st.sidebar.markdown("---")
if not features.empty:
    lo, hi = features["session"].min().date(), features["session"].max().date()
    st.sidebar.caption(f"Price data: {lo} → {hi} (last session)")
if not social.empty and social["created_at"].notna().any():
    st.sidebar.caption(f"Social posts: {len(social):,}")
if not news.empty:
    st.sidebar.caption(f"News articles: {len(news):,}")


# ---------------------------------------------------------------------------
# Header + KPI strip
# ---------------------------------------------------------------------------
st.title("Sentiment-Based Stock Price Prediction")
st.caption(
    "Next-day close forecasts for 10 HKEX / KRX stocks, combining technical "
    "features with multilingual social + news sentiment. **Experimental research "
    "prototype — not investment advice.**"
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
if not forecast.empty:
    ups = int((forecast["predicted_direction"] == "up").sum())
    downs = int((forecast["predicted_direction"] == "down").sum())
    as_of = pd.to_datetime(forecast["as_of_session"], errors="coerce").max()
    gen = pd.to_datetime(forecast["generated_at"], utc=True, errors="coerce").max()
    kpi1.metric("Stocks covered", len(forecast))
    kpi2.metric("Predicted up / down", f"{ups} / {downs}")
    kpi3.metric("Forecast for session", as_of.strftime("%Y-%m-%d") if pd.notna(as_of) else "—")
    kpi4.metric("Generated (UTC)", gen.strftime("%b %d") if pd.notna(gen) else "—",
                help=f"Full timestamp: {gen.isoformat()}" if pd.notna(gen) else None)
else:
    kpi1.metric("Stocks covered", "—")
    kpi2.metric("Predicted up / down", "—")
    kpi3.metric("Forecast for session", "—")
    kpi4.metric("Generated (UTC)", "—")

st.markdown("---")

tabs = st.tabs([
    "🔮 Next-session forecast",
    "📊 Model evaluation",
    "🕯️ Price & sentiment",
    "💬 Social posts",
    "📰 News",
    "🧪 Data quality",
    "⬇️ Export",
])


# ---------------------------------------------------------------------------
# 1. Next-session forecast
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Next trading session forecast")
    st.caption(
        "The model is fit on all history up to the last completed session and "
        "applied to the latest available sentiment (posts/news that have not yet "
        "been consumed by a trading session)."
    )
    if forecast.empty:
        _missing("predict")
    else:
        view = forecast.copy()
        if ticker_sel:
            view = view[view["ticker"].isin(ticker_sel)]
        view["name"] = view["ticker"].map(lambda t: config.ASSET_BY_TICKER[t]["name_en"])

        left, right = st.columns([5, 4])
        with left:
            table = view[[
                "ticker", "name", "last_close", "predicted_next_close",
                "predicted_return", "predicted_direction",
                "social_sentiment", "news_sentiment",
            ]].copy()
            table["predicted_return"] = table["predicted_return"].map(
                lambda v: f"{v:+.2%}" if pd.notna(v) else "—")
            # one compact "last → predicted" column keeps the table inside the
            # panel width (Streamlit caps per-column width)
            table["move"] = [
                f"{_fmt_currency(a, '')} → {_fmt_currency(b, '')}".strip()
                for a, b in zip(view["last_close"], view["predicted_next_close"])
            ]
            for c in ("social_sentiment", "news_sentiment"):
                table[c] = table[c].map(lambda v: f"{v:+.2f}" if pd.notna(v) else "missing")
            table = table.rename(columns={
                "ticker": "Ticker", "name": "Company", "move": "Last → predicted",
                "predicted_return": "Return", "predicted_direction": "Dir.",
                "social_sentiment": "Social", "news_sentiment": "News",
            })[["Ticker", "Company", "Last → predicted", "Return", "Dir.",
                "Social", "News"]]
            st.dataframe(table, hide_index=True, use_container_width=True,
                         column_config={
                             "Ticker": st.column_config.TextColumn(width="small"),
                             "Last → predicted": st.column_config.TextColumn(width="medium"),
                             "Dir.": st.column_config.TextColumn(width="small"),
                         })
            st.caption("Prices in local currency (HKD / KRW).")

        with right:
            chart = view.copy()
            chart["label"] = chart["name"]
            rank = chart.sort_values("predicted_return")
            fig = px.bar(
                rank,
                x="predicted_return", y="label", orientation="h",
                color="predicted_direction",
                color_discrete_map={"up": "#16a34a", "down": "#dc2626"},
                text=rank["predicted_return"].map(lambda v: f"{v:+.2%}"),
            )
            fig.update_layout(
                height=380, margin=dict(l=0, r=10, t=10, b=0),
                xaxis_title="Predicted next-session return",
                yaxis_title="", legend_title="Direction",
                xaxis_tickformat=".1%",
            )
            fig.add_vline(x=0, line_width=1, line_color="#888")
            st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Direction is the sign of the predicted return only — on the holdout "
            "window these models beat the naive baseline on MAE for some stocks "
            "but not all. Treat this as a signal experiment, not a trading system."
        )


# ---------------------------------------------------------------------------
# 2. Model evaluation
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Walk-forward holdout metrics")
    if evaluation.empty:
        _missing("predict")
    else:
        ev = evaluation.copy()
        if ticker_sel:
            ev = ev[ev["ticker"].isin(ticker_sel)]
        ev["name"] = ev["ticker"].map(lambda t: config.ASSET_BY_TICKER[t]["name_en"])

        models = [("naive", "naive_mae"), ("market_only", "market_only_mae"),
                  ("sentiment_enhanced", "sentiment_enhanced_mae")]
        mae_long = ev.melt(
            id_vars=["ticker", "name"], value_vars=[c for _, c in models],
            var_name="model", value_name="mae")
        mae_long["model"] = mae_long["model"].str.replace("_mae", "", regex=False)
        mae_long["model_label"] = mae_long["model"].map(MODEL_LABELS)
        # stock prices differ by orders of magnitude (HKD ~5 vs KRW ~100k), so a
        # raw-currency MAE bar chart is unreadable. Compare relative to naive.
        naive = ev.set_index("ticker")["naive_mae"]
        mae_long["mae_vs_naive"] = mae_long.apply(
            lambda r: r["mae"] / naive.get(r["ticker"], float("nan")), axis=1)
        mae_long["model_label"] = pd.Categorical(
            mae_long["model_label"],
            categories=[MODEL_LABELS[m] for m in ("naive", "market_only", "sentiment_enhanced")],
            ordered=True,
        )

        left, right = st.columns(2)
        with left:
            fig = px.bar(
                mae_long, x="name", y="mae_vs_naive", color="model_label", barmode="group",
                labels={"name": "", "mae_vs_naive": "MAE / naive MAE", "model_label": "Model"},
                color_discrete_map=MODEL_COLORS,
            )
            fig.add_hline(y=1.0, line_dash="dot", line_color="#888",
                          annotation_text="naive baseline")
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=0),
                              legend_title="Model", title="MAE relative to naive (lower = better)")
            st.plotly_chart(fig, use_container_width=True)

        with right:
            dir_cols = {"naive_dir_acc": MODEL_LABELS["naive"],
                        "market_only_dir_acc": MODEL_LABELS["market_only"],
                        "sentiment_enhanced_dir_acc": MODEL_LABELS["sentiment_enhanced"]}
            dir_long = ev.melt(id_vars=["ticker", "name"],
                               value_vars=list(dir_cols), var_name="model", value_name="dir_acc")
            # build the orders from the column keys BEFORE renaming them to labels
            colour_map = {dir_cols[k]: MODEL_COLORS[k.replace("_dir_acc", "")]
                          for k in dir_cols}
            label_order = [dir_cols[k] for k in dir_cols]
            dir_long["model"] = dir_long["model"].map(dir_cols)
            fig = px.bar(
                dir_long, x="name", y="dir_acc", color="model", barmode="group",
                labels={"name": "", "dir_acc": "Directional accuracy", "model": "Model"},
                color_discrete_map=colour_map,
                category_orders={"model": label_order},
            )
            fig.update_layout(height=380, margin=dict(l=0, r=10, t=30, b=0),
                              yaxis_tickformat=".0%", legend_title="Model",
                              title="Next-day direction accuracy")
            fig.add_hline(y=0.5, line_dash="dot", line_color="#888",
                          annotation_text="coin flip", annotation_position="top left")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Per-stock table")
        show = ev[[
            "ticker", "name", "test_rows", "test_from", "test_to",
            "naive_mae", "market_only_mae", "sentiment_enhanced_mae",
            "naive_dir_acc", "market_only_dir_acc", "sentiment_enhanced_dir_acc",
        ]].copy()
        for c in ("naive_dir_acc", "market_only_dir_acc", "sentiment_enhanced_dir_acc"):
            show[c] = show[c].map(lambda v: f"{v:.0%}" if pd.notna(v) else "—")
        st.dataframe(show.round(4), hide_index=True, use_container_width=True)

        if "sentiment_enhanced_mae" in ev and "market_only_mae" in ev:
            better = int((ev["sentiment_enhanced_mae"] < ev["market_only_mae"]).sum())
            delta = (ev["sentiment_enhanced_mae"] - ev["market_only_mae"]).mean()
            verdict = "improves" if delta < 0 else "does not improve"
            st.warning(
                f"**Sentiment {verdict} MAE** vs market-only on {better}/{len(ev)} "
                f"stocks (avg ΔMAE {delta:+.2f}). This is *experimental*: only ~"
                f"{config.SOCIAL_LOOKBACK_DAYS} days of social history, so the "
                "sentiment-enhanced model cannot be reliably trained yet."
            )


# ---------------------------------------------------------------------------
# 3. Price & sentiment
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Price history with sentiment overlay")
    if features.empty:
        _missing("features")
    else:
        options = ticker_sel or [t for t in config.TICKERS if t in set(features["ticker"])]
        if not options:
            st.info("No tickers selected.")
        else:
            chosen = st.selectbox("Ticker", options, format_func=_ticker_label)
            g = features[features["ticker"] == chosen].sort_values("session")
            asset = config.ASSET_BY_TICKER[chosen]

            window = st.radio("Window", ["3M", "6M", "1Y", "All"],
                              horizontal=True, index=2)
            days = {"3M": 90, "6M": 182, "1Y": 365}.get(window)
            if days:
                g = g[g["session"] >= g["session"].max() - pd.Timedelta(days=days)]

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=g["session"], y=g["close"], name="Close",
                line=dict(color="#2563eb", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=g["session"], y=g["close"].rolling(20).mean(),
                name="SMA 20", line=dict(color="#f59e0b", width=1, dash="dot"),
            ))
            fig.update_layout(
                height=380, margin=dict(l=0, r=0, t=10, b=0),
                yaxis_title=f"Close ({asset['currency']})", legend_orientation="h",
                legend=dict(y=1.1),
            )
            st.plotly_chart(fig, use_container_width=True)

            s1, s2 = st.columns(2)
            with s1:
                sent = g.dropna(subset=["social_sentiment"])
                if sent.empty:
                    st.info("No social sentiment aligned to these sessions "
                            f"({asset['exchange']} social coverage is thin).")
                else:
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=sent["session"], y=sent["social_sentiment"],
                        name="Social sentiment",
                        marker_color=["#16a34a" if v > 0 else "#dc2626"
                                      for v in sent["social_sentiment"]],
                    ))
                    fig.add_trace(go.Scatter(
                        x=sent["session"], y=sent["social_sentiment"].rolling(3, min_periods=1).mean(),
                        name="3-obs mean", line=dict(color="#111827", width=2),
                    ))
                    fig.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0),
                                      title="Social sentiment (−1 … +1)", yaxis_range=[-1, 1],
                                      legend_orientation="h")
                    st.plotly_chart(fig, use_container_width=True)
            with s2:
                nsent = g.dropna(subset=["news_sentiment"])
                if nsent.empty:
                    st.info("No news sentiment aligned to these sessions.")
                else:
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=nsent["session"], y=nsent["news_sentiment"],
                        name="News sentiment",
                        marker_color=["#16a34a" if v > 0 else "#dc2626"
                                      for v in nsent["news_sentiment"]],
                    ))
                    fig.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0),
                                      title="News sentiment (−1 … +1)", yaxis_range=[-1, 1],
                                      showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### Feature snapshot (latest session)")
            latest = g.iloc[-1]
            cols = st.columns(6)
            cols[0].metric("Close", _fmt_currency(latest["close"], asset["currency"]))
            cols[1].metric("1-day return", f"{latest['ret_1d']:+.2%}"
                           if pd.notna(latest["ret_1d"]) else "—")
            cols[2].metric("RSI(14)", f"{latest['rsi_14']:.1f}"
                           if pd.notna(latest["rsi_14"]) else "—")
            cols[3].metric("Close vs SMA20", f"{latest['close_over_sma20']:+.2%}"
                           if pd.notna(latest["close_over_sma20"]) else "—")
            cols[4].metric("Volatility (20d)", f"{latest['vol_20d']:.2%}"
                           if pd.notna(latest["vol_20d"]) else "—")
            cols[5].metric("Social posts session", int(latest["social_volume"]))


# ---------------------------------------------------------------------------
# 4. Social posts
# ---------------------------------------------------------------------------
def _feed(frame: pd.DataFrame, ts_col: str, text_col: str):
    if frame.empty:
        return
    sub = frame.copy()
    if ticker_sel:
        sub = sub[sub["ticker"].isin(ticker_sel)]
    if sub.empty:
        st.info("No rows match the current filters.")
        return

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        labels = sorted(sub["sentiment_label"].dropna().unique())
        sel = st.multiselect("Sentiment", labels, default=labels, key=f"sl_{ts_col}")
    with c2:
        query = st.text_input("Search text", key=f"q_{ts_col}")
    with c3:
        sort = st.selectbox("Sort", ["Newest", "Most negative", "Most positive"],
                            key=f"s_{ts_col}")

    if sel:
        sub = sub[sub["sentiment_label"].isin(sel)]
    if query:
        sub = sub[sub[text_col].fillna("").str.contains(query, case=False, regex=False)]
    if sort == "Newest":
        sub = sub.sort_values(ts_col, ascending=False)
    elif sort == "Most negative":
        sub = sub.sort_values("sentiment", ascending=True)
    else:
        sub = sub.sort_values("sentiment", ascending=False)

    st.caption(f"{len(sub):,} rows")
    show_cols = [c for c in ["ticker", "source", "sentiment", "sentiment_label",
                             ts_col, text_col] if c in sub.columns]
    styled = _style_sentiment(sub[show_cols].head(300))
    st.dataframe(styled, hide_index=True, use_container_width=True, height=420)

    dist = sub.groupby(["ticker", "sentiment_label"]).size().reset_index(name="n")
    if not dist.empty:
        fig = px.bar(dist, x="ticker", y="n", color="sentiment_label",
                     color_discrete_map=SENTIMENT_COLORS, barmode="stack",
                     labels={"n": "posts", "ticker": "", "sentiment_label": "Sentiment"})
        fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0),
                          legend_title="Sentiment")
        st.plotly_chart(fig, use_container_width=True)


with tabs[3]:
    st.subheader("Social media posts")
    if social.empty:
        _missing("sentiment")
    else:
        st.caption(
            "LIHKG (HK), Naver 종목토론실 (KR) and Telegram. Each post is aligned to "
            "the trading session that can actually use it (no look-ahead)."
        )
        _feed(social, "created_at", "text")


# ---------------------------------------------------------------------------
# 5. News
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Financial news")
    if news.empty:
        _missing("sentiment")
    else:
        st.caption("Articles from Exa, aligned to the next tradable session per exchange.")
        _feed(news, "published_at", "title")


# ---------------------------------------------------------------------------
# 6. Data quality
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Data quality & coverage")
    if features.empty:
        _missing("features")
    else:
        recent = features[
            features["session"] >= features["session"].max()
            - pd.Timedelta(days=config.SOCIAL_LOOKBACK_DAYS)
        ]
        cov = recent.groupby("ticker").agg(
            sessions=("session", "size"),
            social_coverage=("social_missing", lambda s: 1 - s.mean()),
            news_coverage=("news_missing", lambda s: 1 - s.mean()),
            social_posts=("social_volume", "sum"),
            news_articles=("news_volume", "sum"),
        ).reset_index()
        cov["name"] = cov["ticker"].map(lambda t: config.ASSET_BY_TICKER[t]["name_en"])
        cov["order"] = cov["ticker"].map(lambda t: config.TICKERS.index(t) if t in config.TICKERS else 99)
        cov = cov.sort_values("order").reset_index(drop=True)  # HKEX first, then KRX

        fig = px.bar(
            cov.melt(id_vars=["ticker", "name", "order"],
                     value_vars=["social_coverage", "news_coverage"],
                     var_name="source", value_name="coverage"),
            x="name", y="coverage", color="source", barmode="group",
            color_discrete_map={"social_coverage": "#1d4ed8", "news_coverage": "#93c5fd"},
            category_orders={"name": cov["name"].tolist()},
            labels={"name": "", "coverage": "Share of sessions with data",
                    "source": "Source"},
        )
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=30, b=0),
                          yaxis_tickformat=".0%", legend=dict(orientation="h", y=1.15),
                          title=f"Sentiment coverage over the last "
                                f"{config.SOCIAL_LOOKBACK_DAYS} days")
        st.plotly_chart(fig, use_container_width=True)

        table = cov.drop(columns=["order"]).copy()
        table["social_coverage"] = table["social_coverage"].map(lambda v: f"{v:.0%}")
        table["news_coverage"] = table["news_coverage"].map(lambda v: f"{v:.0%}")
        st.dataframe(table.rename(columns={
            "ticker": "Ticker", "name": "Company", "sessions": "Sessions",
            "social_coverage": "Social coverage", "news_coverage": "News coverage",
            "social_posts": "Social posts", "news_articles": "News articles",
        }), hide_index=True, use_container_width=True)

        st.markdown("#### Sentiment backend")
        backends = pd.concat([
            social.assign(kind="social") if "sentiment_backend" in social else pd.DataFrame(),
            news.assign(kind="news") if "sentiment_backend" in news else pd.DataFrame(),
        ])
        if not backends.empty:
            counts = backends.groupby(["kind", "sentiment_backend"]).size().reset_index(name="n")
            st.dataframe(counts.rename(columns={
                "kind": "Source", "sentiment_backend": "Backend", "n": "Rows"}),
                hide_index=True, use_container_width=True)
            st.caption(
                "`lexicon` = VADER + compact ZH/KO financial lexicons (always "
                "available). `transformer` = multilingual DistilBERT, used when a "
                "torch wheel exists for the platform."
            )

        st.markdown("#### Missing ≠ neutral")
        st.caption(
            "A stock/day with no posts keeps `social_sentiment = NaN` and "
            "`social_missing = 1`; it is never silently scored as neutral. Models "
            "impute explicitly using training medians."
        )
        miss = features.groupby("ticker")[["social_missing", "news_missing"]].mean()
        miss = miss.rename(index=lambda t: config.ASSET_BY_TICKER[t]["name_en"],
                           columns={"social_missing": "social missing",
                                    "news_missing": "news missing"})
        st.dataframe((miss * 100).round(1).astype(str) + " %",
                     use_container_width=True)


# ---------------------------------------------------------------------------
# 7. Export
# ---------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Export / download")
    st.caption("Download the pipeline artifacts as CSV (the same files used above).")
    exports = [
        ("Final per-stock report", config.REPORT_PATH),
        ("Next-session forecast", config.RESULTS_DIR / "next_session_forecast.csv"),
        ("Model evaluation", config.EVALUATION_PATH),
        ("Per-row predictions", config.PREDICTIONS_PATH),
        ("Daily feature matrix", config.DAILY_FEATURES_PATH),
        ("Social posts + sentiment", config.SENTIMENT_SOCIAL_PATH),
        ("News + sentiment", config.SENTIMENT_NEWS_PATH),
        ("Raw prices", config.RAW_PRICES_PATH),
    ]
    for label, path in exports:
        if path.exists():
            st.download_button(
                f"⬇️ {label}  ({path.name})",
                data=path.read_bytes(),
                file_name=path.name,
                mime="text/csv",
                key=f"dl_{path.name}",
            )
        else:
            st.button(f"{label} — not generated yet", disabled=True, key=f"x_{path.name}")

st.markdown("---")
st.caption(
    "Research prototype. Predictions are experimental signals, **not investment "
    "advice**. Only ~"
    f"{config.SOCIAL_LOOKBACK_DAYS} days of social data are collected, so the "
    "sentiment-enhanced comparison is labelled experimental."
)
