"""Lookahead-safe price context for the market-expert agent.

Everything here uses only daily bars dated STRICTLY BEFORE the filing's date,
so nothing on or after the filing day can leak in (a filing's own day is
excluded even when it landed pre-market: the conservative choice). Past
earnings reactions use only earlier filings whose reaction window closed
before this one.

Contexts are computed offline by scripts/build_price_context.py and shipped as
data/price_context.json, so the hosted backend never calls yfinance at
request time.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.score_signals import filed_after_market_close

ROOT = Path(__file__).resolve().parents[2]
CONTEXT_PATH = ROOT / "data" / "price_context.json"
MAX_PRIOR = 4


def context_key(ticker: str, fiscal_quarter: str | None) -> str:
    return f"{ticker}|{fiscal_quarter}"


def _naive_dates(index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def next_session_return(prices: pd.DataFrame, filed_datetime: str):
    """Open of the first valid session after the filing to the close of the
    session after it (the same entry rule as the backtest). None if the bars
    don't cover it."""
    dates = _naive_dates(prices.index)
    filed_date = pd.Timestamp(filed_datetime).normalize()
    after = prices[dates > filed_date] if filed_after_market_close(filed_datetime) else prices[dates >= filed_date]
    if len(after) < 2:
        return None
    entry, exit_price = after.iloc[0]["Open"], after.iloc[1]["Close"]
    if not np.isfinite(entry) or not np.isfinite(exit_price) or entry == 0:
        return None
    return float((exit_price - entry) / entry)


def _r(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def compute_context(prices: pd.DataFrame, filed_datetime: str, prior_filed: list[str]) -> dict | None:
    """prices: daily bars with Open/Close and a date index. prior_filed:
    filed_datetime strings of this ticker's EARLIER filings."""
    dates = _naive_dates(prices.index)
    filed_date = pd.Timestamp(filed_datetime).normalize()
    before = prices[dates < filed_date]
    closes = before["Close"].dropna()
    if len(closes) < 22:
        return None

    last = float(closes.iloc[-1])

    def ret(n: int):
        return float(last / closes.iloc[-1 - n] - 1) if len(closes) > n else None

    year = closes.iloc[-252:]
    daily = closes.pct_change().dropna().iloc[-21:]
    reactions = []
    for pf in sorted(prior_filed)[-MAX_PRIOR:]:
        if pd.Timestamp(pf).normalize() >= filed_date:
            continue
        r = next_session_return(before, pf)  # `before` guarantees no bar from the filing day on
        if r is not None:
            reactions.append({"filed": str(pd.Timestamp(pf).date()), "next_session_return": round(r, 4)})

    return {
        "as_of": str(_naive_dates(closes.index)[-1].date()),
        "last_close": round(last, 2),
        "ret_5d": _r(ret(5)),
        "ret_21d": _r(ret(21)),
        "ret_63d": _r(ret(63)),
        "pct_from_52w_high": _r(last / float(year.max()) - 1),
        "pct_from_52w_low": _r(last / float(year.min()) - 1),
        "vol_21d_annualized": _r(float(daily.std() * np.sqrt(252))) if len(daily) > 5 else None,
        "prior_reactions": reactions,
    }


def load_price_context(ticker: str, fiscal_quarter: str | None, path: Path | None = None) -> dict | None:
    path = path or CONTEXT_PATH
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get(context_key(ticker, fiscal_quarter))


def render_context(ctx: dict | None) -> str:
    """Compact text the market-expert agent reads."""
    if not ctx:
        return "(no price data available for this filing)"

    def pct(v):
        return "n/a" if v is None else f"{v * 100:+.1f}%"

    lines = [
        f"Price data as of {ctx['as_of']} (the last session BEFORE the filing):",
        f"- last close ${ctx['last_close']}",
        f"- trailing return: 5d {pct(ctx['ret_5d'])}, 21d {pct(ctx['ret_21d'])}, 63d {pct(ctx['ret_63d'])}",
        f"- vs 52-week range: {pct(ctx['pct_from_52w_high'])} from high, {pct(ctx['pct_from_52w_low'])} from low",
        f"- 21d annualized volatility: {pct(ctx['vol_21d_annualized'])}",
    ]
    if ctx["prior_reactions"]:
        lines.append("- stock's next-session move after its previous earnings filings: " + ", ".join(
            f"{r['filed']} {pct(r['next_session_return'])}" for r in ctx["prior_reactions"]))
    return "\n".join(lines)
