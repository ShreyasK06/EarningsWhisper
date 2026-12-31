# Architecture

```mermaid
flowchart TD
    EDGAR[SEC EDGAR 8-K Item 2.02] --> FETCH[src/ingestion/fetch.py]
    FETCH --> PARSE[parse.py<br/>EX-99.1 + ACCEPTANCE-DATETIME]
    PARSE --> PROC[data/processed/TICKER_accession.json]
    PROC --> CHUNK[chunk.py<br/>section-aware]
    CHUNK --> CJ[data/processed/chunks.jsonl]
    CJ --> EMBED[embed.py bge-small]
    EMBED --> Q[(qdrant_data/ local Qdrant<br/>earnings_chunks)]
    Q --> DENSE[dense.py]
    CJ --> BM25[bm25.py]
    DENSE --> HYB[hybrid.py RRF]
    BM25 --> HYB
    HYB --> RR[rerank.py reranked_search<br/>default]
    RR --> GEN[generation/generate.py<br/>Signal with citations]
    RR --> AG[agents/orchestrator.py<br/>run_debate / run_panel]
    GEN --> EV[eval/faithfulness.py]
    GEN --> BT[backtest/score_signals.py<br/>yfinance forward returns]
    RR --> API[api/main.py /chat /tickers]
    GEN --> API
    AG --> API
    PC[data/price_context.json<br/>data/panels.json] --> API
    API --> FE[frontend/ React on GitHub Pages]
    FE --> FB[(Firebase Auth + Firestore chat history)]
```

## Request flow (`/chat`, `api/main.py`)
1. Guards: per-IP rate limit, global daily cap, message length, bounded session count, reply cache keyed on (ticker, normalized message, mode) (`api/guards.py`).
2. Route: a short keyword fast path, else an LLM router classifies the message as `directional`, `mixed` or `question`.
3. `question` (or `mixed` in single mode): `reranked_search` for the ticker, then a grounded answer with chunk_id citations.
4. `directional`: `generate_signal` for the latest fiscal quarter. In `mode: "multi"`, the agent panel answers instead, from `data/panels.json` when precomputed, else live under a stricter limit, and falls back to the single agent on failure.
5. `/tickers` lists `config.TICKERS`.

## Offline flows
- `scripts/ingest_all.py`: fetch, parse, chunk, embed.
- `scripts/evaluate.py`, `scripts/eval_sweep.py`: retrieval metrics into `src/eval/metrics.db` (gitignored).
- `scripts/backtest.py`: a signal per filing, scored against forward returns.
- `scripts/compare_pipelines.py`: single vs debate, writes `docs/multi_agent_comparison.md`.
- `scripts/build_price_context.py`, `scripts/precompute_panels.py`: inputs the hosted backend reads so it never calls yfinance at request time.

The backend container ships the pre-built index and processed data and never re-ingests (`Dockerfile`).
