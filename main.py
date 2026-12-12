"""
main.py
=======
Command-line entry point for the Sentiment-Based Stock Prediction Agent.

Each sub-command runs one pipeline stage. Stages write their output to
`data/` so you can run them independently and inspect the result.

Usage
-----
    python main.py config          # show config (no API calls)
    python main.py prices          # Phase 2: download prices with yfinance
    python main.py social          # Phase 3: scrape social posts with Apify
    python main.py news            # Phase 3: fetch news with Exa
    python main.py sentiment       # Phase 4: score social + news sentiment
    python main.py features        # Phase 5: build daily feature matrix
    python main.py predict         # Phase 5: train models + evaluate
    python main.py report          # build the per-stock final report CSV
    python main.py dashboard       # launch the Streamlit dashboard
    python main.py all             # run the whole pipeline end-to-end

Flags
-----
    --dry-run / --no-dry-run   override the DRY_RUN env setting
                               (dry-run = print payloads, never spend credits)

Notes
-----
* Stages import their modules lazily, so a missing optional dependency
  (e.g. transformers) only breaks the stage that needs it.
* Every stage is defensive: if there is no data yet, it says so and exits
  cleanly instead of raising a stack trace.
"""
from __future__ import annotations

import argparse
import sys

import config


def _stage_prices():
    import market_data
    market_data.fetch_all_prices()


def _stage_social(dry_run: bool):
    import scraper
    scraper.collect_all(ctx={"dry_run": dry_run})


def _stage_news(dry_run: bool):
    import news
    news.collect_all(ctx={"dry_run": dry_run})


def _stage_sentiment():
    import sentiment
    sentiment.score_social()
    sentiment.score_news()


def _stage_features():
    import features
    features.build_daily_features()


def _stage_predict():
    import prediction
    prediction.run_all()


def _stage_report():
    import prediction
    prediction.build_final_report()


def _stage_dashboard():
    import subprocess
    from pathlib import Path
    app = Path(__file__).resolve().parent / "dashboard.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], check=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stock-ai-agent",
        description="Sentiment-Based Stock Prediction Agent (HKEX + KRX)",
    )
    p.add_argument(
        "command",
        choices=[
            "config", "prices", "social", "news", "sentiment",
            "features", "predict", "report", "dashboard", "all",
        ],
        help="pipeline stage to run",
    )
    p.add_argument(
        "--dry-run", dest="dry_run", action="store_true", default=None,
        help="print Apify payloads without running them (no cost)",
    )
    p.add_argument(
        "--no-dry-run", dest="dry_run", action="store_false",
        help="actually call the paid Apify actors",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    dry_run = config.DRY_RUN if args.dry_run is None else args.dry_run
    cmd = args.command

    print(f"== stock-ai-agent :: {cmd}  (dry_run={dry_run}) ==")

    if cmd == "config":
        import subprocess
        subprocess.run([sys.executable, str(config.ROOT_DIR / "config.py")], check=False)
        return 0
    if cmd == "prices":
        _stage_prices()
    elif cmd == "social":
        _stage_social(dry_run)
    elif cmd == "news":
        _stage_news(dry_run)
    elif cmd == "sentiment":
        _stage_sentiment()
    elif cmd == "features":
        _stage_features()
    elif cmd == "predict":
        _stage_predict()
    elif cmd == "report":
        _stage_report()
    elif cmd == "dashboard":
        _stage_dashboard()
        return 0
    elif cmd == "all":
        _stage_prices()
        _stage_social(dry_run)
        _stage_news(dry_run)
        _stage_sentiment()
        _stage_features()
        _stage_predict()
        _stage_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
