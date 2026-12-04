"""Build data/price_context.json: lookahead-safe price context for every filing.

    python scripts/build_price_context.py

One yfinance download per ticker, then a pure computation per filing (see
src/agents/market_data.py). The JSON is committed so the hosted backend never
needs the network for this.
"""
import json
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import yfinance as yf

from scripts.backtest import list_filings
from src.agents.market_data import CONTEXT_PATH, compute_context, context_key


def main():
    by_ticker = defaultdict(list)
    for f in list_filings():
        by_ticker[f["ticker"]].append(f)

    out, skipped = {}, []
    for ticker, filings in sorted(by_ticker.items()):
        filings.sort(key=lambda f: f["filed_datetime"])
        start = pd.Timestamp(filings[0]["filed_datetime"]) - timedelta(days=500)
        end = pd.Timestamp(filings[-1]["filed_datetime"]) + timedelta(days=10)
        prices = yf.Ticker(ticker).history(start=start, end=end)
        if prices.empty:
            skipped += [(ticker, f["fiscal_quarter"]) for f in filings]
            print(f"{ticker}: no price data")
            continue
        for i, f in enumerate(filings):
            prior = [p["filed_datetime"] for p in filings[:i]]
            ctx = compute_context(prices, f["filed_datetime"], prior)
            if ctx is None:
                skipped.append((ticker, f["fiscal_quarter"]))
                continue
            out[context_key(ticker, f["fiscal_quarter"])] = ctx
        print(f"{ticker}: {len(filings)} filings")

    CONTEXT_PATH.write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {len(out)} contexts to {CONTEXT_PATH}; skipped {len(skipped)}: {skipped[:10]}")


if __name__ == "__main__":
    main()
