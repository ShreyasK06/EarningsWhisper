import json

import numpy as np
import pandas as pd

from src.agents import market_data as md


def bars(n=400, start="2025-01-02", drift=0.001):
    idx = pd.bdate_range(start, periods=n)
    close = 100 * np.cumprod(1 + np.full(n, drift))
    return pd.DataFrame({"Open": close * 0.999, "Close": close}, index=idx)


def test_context_ignores_every_bar_on_or_after_the_filing_date():
    prices = bars()
    filed = "2026-06-10T16:30:00"
    clean = md.compute_context(prices, filed, [])
    poisoned = prices.copy()
    poisoned.loc[poisoned.index >= "2026-06-10", ["Open", "Close"]] = 1e9
    assert md.compute_context(poisoned, filed, []) == clean
    assert clean["as_of"] < "2026-06-10"


def test_trailing_returns_and_range_are_computed_from_prior_closes():
    prices = bars(drift=0.001)
    ctx = md.compute_context(prices, "2026-06-10T16:30:00", [])
    assert ctx["ret_21d"] > 0 and ctx["ret_63d"] > ctx["ret_21d"]
    assert ctx["pct_from_52w_high"] == 0.0  # steadily rising: last close is the high
    assert ctx["pct_from_52w_low"] > 0


def test_too_little_history_returns_none():
    assert md.compute_context(bars(n=10), "2025-02-01T10:00:00", []) is None


def test_prior_reactions_use_next_session_and_skip_future_filings():
    prices = bars()
    filed = "2026-06-10T16:30:00"
    ctx = md.compute_context(prices, filed, ["2026-03-10T16:30:00", "2026-09-01T16:30:00", "2025-12-10T07:00:00"])
    got = {r["filed"] for r in ctx["prior_reactions"]}
    assert got == {"2026-03-10", "2025-12-10"}  # the later filing is excluded
    assert all(isinstance(r["next_session_return"], float) for r in ctx["prior_reactions"])


def test_after_close_filing_enters_next_session_open():
    prices = bars()
    d = prices.index[200]
    after_close = f"{d.date()}T16:30:00"
    r = md.next_session_return(prices, after_close)
    entry, exit_ = prices.iloc[201]["Open"], prices.iloc[202]["Close"]
    assert abs(r - (exit_ - entry) / entry) < 1e-12
    pre_market = f"{d.date()}T07:00:00"
    r2 = md.next_session_return(prices, pre_market)  # may enter that day's own open
    assert abs(r2 - (prices.iloc[201]["Close"] - prices.iloc[200]["Open"]) / prices.iloc[200]["Open"]) < 1e-12


def test_load_and_render(tmp_path):
    ctx = {"as_of": "2026-06-09", "last_close": 123.45, "ret_5d": 0.01, "ret_21d": -0.02, "ret_63d": 0.05,
           "pct_from_52w_high": -0.1, "pct_from_52w_low": 0.4, "vol_21d_annualized": 0.25,
           "prior_reactions": [{"filed": "2026-03-10", "next_session_return": -0.03}]}
    p = tmp_path / "ctx.json"
    p.write_text(json.dumps({md.context_key("AAPL", "2026Q2"): ctx}))
    assert md.load_price_context("AAPL", "2026Q2", path=p) == ctx
    assert md.load_price_context("AAPL", "2099Q1", path=p) is None
    assert md.load_price_context("AAPL", "2026Q2", path=tmp_path / "missing.json") is None
    text = md.render_context(ctx)
    assert "123.45" in text and "-3.0%" in text and "BEFORE the filing" in text
    assert "no price data" in md.render_context(None)
