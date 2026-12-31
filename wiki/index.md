# Wiki index: EarningsWhisper

**What this project is.** A RAG system over SEC 8-K earnings-release filings (EX-99.1) for 20 large-cap tickers. It retrieves grounded excerpts (dense, BM25, RRF hybrid, cross-encoder rerank), generates structured bullish / bearish / neutral signals with enforced citations, judges them for faithfulness, and backtests them against forward returns. A FastAPI backend and a React frontend (GitHub Pages, Firebase sign-in) sit on top, plus an optional multi-agent debate / "agent panel" mode. Headline result per README: no predictive edge (48.44% hit rate on 64 directional signals).

Read this page first, then only the pages you need.

## Start here
- [overview.md](overview.md): purpose, stack, live demo, current status.
- [architecture.md](architecture.md): EDGAR to Qdrant to retrieval to generation to eval/backtest to API and UI.
- [how-to-run.md](how-to-run.md): setup, ingest, eval, signals, backtest, API, frontend, deploy, env var names.

## Components
- [components/ingestion.md](components/ingestion.md): `src/ingestion/` fetch, parse, section-aware chunk, embed into Qdrant.
- [components/retrieval.md](components/retrieval.md): `src/retrieval/` dense, BM25, hybrid RRF, reranked (default).
- [components/generation.md](components/generation.md): `src/generation/` LLM client (Gemini / Claude), Signal schema, budget cap.
- [components/agents.md](components/agents.md): `src/agents/` debate and agent-panel pipelines (bull, bear, market expert, skeptic, arbiter).
- [components/eval-and-backtest.md](components/eval-and-backtest.md): `src/eval/`, `src/backtest/`, golden set, comparison report.
- [components/api-and-frontend.md](components/api-and-frontend.md): `api/` FastAPI `/chat`, `/tickers`, abuse guards; `frontend/` React + Vite + Firebase.

## Reference
- [decisions.md](decisions.md): design choices and why.
- [log.md](log.md): append-only history of wiki operations.
