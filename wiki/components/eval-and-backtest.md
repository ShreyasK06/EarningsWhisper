# Eval and backtest (`src/eval/`, `src/backtest/`)

## Eval
| File | Role |
|---|---|
| `metrics.py` | Pure `recall_at_k`, `precision_at_k`, `reciprocal_rank`, `ndcg_at_k` over chunk_id lists. |
| `run_eval.py` | `evaluate` (one config) and `sweep` (every config x k=1/3/5/10) against `data/golden/eval_set.jsonl`. |
| `metrics_db.py` | SQLite log of runs at `src/eval/metrics.db` (gitignored), one row per config change with a `config_hash` (README). |
| `faithfulness.py` | LLM judge grading each claim supported / unsupported / contradicted against its excerpts. Docstring: spot-check the judge by hand before trusting it. |
| `compare.py` | Single vs debate head-to-head; LLM, index and yfinance are injected so the logic is testable with fakes. Writes `docs/multi_agent_comparison.md` via `scripts/compare_pipelines.py`. |

Golden set: 47 questions, 20 hand-labeled and 27 AI-drafted then AI-verified with `scripts/suggest_questions.py` (README "Golden-set provenance"). Per-question analysis: `scripts/error_analysis.py`.

## Backtest
`src/backtest/score_signals.py`: `filed_after_market_close`, `forward_return`, `score`. Entry is the next session's open unless the filing landed strictly before 9:30 ET, derived from the SEC acceptance time. One-day horizon, no transaction costs (README). CLI: `scripts/backtest.py`.

## Gotchas
- The `hit` column is cast to Python `bool`; `numpy.bool_` summed in an object column ORs instead of counting, which once printed a 1.56% hit rate. Regression test: `tests/backtest/test_score_signals.py` (README).
- Faithfulness was only measured on 3 signals (`scripts/run_signal.py` runs for AAPL, MSFT, NVDA); `scripts/backtest.py` does not judge all 75 (README).
- Tests: `tests/eval/`, `tests/backtest/`.
