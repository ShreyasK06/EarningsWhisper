# Agents (`src/agents/`)

## What it does
Two multi-agent alternatives to `generate_signal()`, both in `orchestrator.py`:
- `run_debate`: retriever, then bull and bear in parallel, optional rebuttal, skeptic audit, arbiter.
- `run_panel`: the UI's "agent panel" mode, which adds a market expert. Used only for decision-type asks in `mode: "multi"`.

## Key files
| File | Role |
|---|---|
| `retriever.py` | LLM-expands queries, runs each through `reranked_search`, fuses with RRF; falls back to the fixed queries if the LLM fails. |
| `analysts.py` | `AnalystAgent`: same machinery for bull and bear, opposed mandates, verbatim quotes. |
| `market.py` | `MarketExpertAgent`: judges whether the news looks priced in. |
| `market_data.py` | Lookahead-safe price context: only daily bars strictly before the filing date. Built offline into `data/price_context.json` by `scripts/build_price_context.py`. |
| `skeptic.py` | Stage 1 deterministic span check against the cited chunk (normalized, token-overlap fallback); stage 2 LLM check that the quote supports the thesis. Failed claims are dropped. |
| `arbiter.py` | Sees only verified claims plus verification rates; output re-filtered so it cannot cite unverified evidence. |
| `schemas.py` | `Argument`, `ClaimAudit`, `SkepticReport`, `MarketView`, `DebateTrace`, `PanelTrace`. |
| `panel_log.py` | Turns a `PanelTrace` into the UI debate log; stores precomputed runs in `data/panels.json` keyed `TICKER|FISCAL_QUARTER` (written by `scripts/precompute_panels.py`). |

## Results (`docs/multi_agent_comparison.md`, 75 filings)
Hit rate 48.8% single vs 52.8% debate (sign test p = 1.000), faithfulness 0.98 vs 0.87, 10.8 vs 66.6 s per filing. No evidence debate helps. The three-analyst panel has not been measured (README).

## Gotchas
- Live panel runs take about a minute and are limited by `RATE_LIMIT_PANEL_PER_IP` (default 5) and `RATE_LIMIT_PANEL_DAILY_CAP` (default 60) (`api/guards.py`).
- Tests poison later bars to prove no lookahead (`tests/agents/test_market_data.py`, per README).
- Tests: `tests/agents/`, `tests/api/test_panel_chat.py`.
