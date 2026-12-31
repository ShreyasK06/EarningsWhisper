# Decisions

| Decision | Why | Source |
|---|---|---|
| RRF for hybrid, not score averaging | Cosine is in [0,1], BM25 is unbounded; RRF uses rank only | README; `src/retrieval/hybrid.py` |
| `reranked_search` is the default | Won on the 47-question golden set; promoted only after evidence changed | README "How the default retriever changed" |
| `supporting_claims` `min_length=1` | Makes an uncited signal a validation error | `src/generation/schema.py` |
| Entry at next session open unless filed before 9:30 ET, from SEC acceptance time | Avoids intraday lookahead and wrong caller flags | `src/backtest/score_signals.py`; README |
| Filter retrieval by ticker and fiscal quarter | One signal per filing, not blended quarters | README design decisions |
| Section-aware chunking, no fixed windows | Press releases mix narrative and tables | `src/ingestion/chunk.py` docstring |
| BGE query prefix, raw documents | Skipping the prefix costs retrieval accuracy | `src/ingestion/embed.py` docstring |
| Qdrant local on-disk mode, index committed | No server needed; deployed container ships the index | `config.py`; `.gitignore`; `Dockerfile` |
| Provider-agnostic `LLMClient` | Swap providers with `LLM_BACKEND` | `src/generation/llm_client.py` |
| Never retry a 429 without `retryDelay` | That means daily quota is gone | README; `llm_client.py` |
| Default Gemini model `gemini-3.1-flash-lite` | Separate quota pool from a model with a 20/day cap | README "LLM backend" |
| Hard spend cap `ANTHROPIC_BUDGET_USD` | Stop loops or traffic overspending credit | `src/generation/budget.py` |
| Claude Haiku at low effort by default | About 20x cheaper per token than Sonnet (per `config.py` comment) | `config.py` |
| Skeptic verifies quotes deterministically before any LLM check | Free, and arbiter can only cite verified evidence | `src/agents/skeptic.py`, `arbiter.py` |
| Precompute price context and latest-quarter panels | Hosted backend never calls yfinance at request time; instant answers | `scripts/build_price_context.py`, `scripts/precompute_panels.py` |
| In-process rate limits and cache on `/chat` | Every call can spend API credit on a public endpoint | `api/guards.py` |
| Cloud Run over HF Spaces | HF now charges for Docker Spaces | README "Hosting the backend" |
| Keep-warm ping every 5 minutes | Scale-to-zero cold start took about 135s through the live site | `.github/workflows/keep-warm.yml`; `frontend/src/api.js` |
| Report the null backtest and the aggregation bug in the README | Honest reporting is the project's stated rule | README |
| Disclose AI-drafted golden questions separately | Risk of circularity vs human labels | README "Golden-set provenance" |
