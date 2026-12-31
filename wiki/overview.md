# Overview

## Purpose
Test whether the qualitative language in earnings press releases (attribution of beats, guidance wording, hedging) carries a signal that a retrieval-grounded LLM can turn into better-than-chance direction calls. The README states its own falsification criterion: if it can't beat a coin flip on hit rate, the infrastructure doesn't matter.

## Stack
- Python: FastAPI, uvicorn, pydantic 2, sec-edgar-downloader, BeautifulSoup/lxml, nltk, sentence-transformers (`BAAI/bge-small-en-v1.5`, cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`), qdrant-client (local on-disk mode), rank-bm25, google-genai, anthropic, yfinance, scikit-learn (`requirements.txt`, `config.py`, `Dockerfile`).
- Frontend: React 19 + Vite 8, Firebase 12 (Auth + Firestore), oxlint (`frontend/package.json`).
- Hosting: GitHub Pages for the frontend (`.github/workflows/deploy-pages.yml`); backend on Google Cloud Run via `scripts/deploy_cloud_run.sh` (a Hugging Face Spaces path also exists in `scripts/deploy_hf_space.py`).

## What's live
- Frontend: https://shreyask06.github.io/EarningsWhisper/ (per README).
- Backend: a Cloud Run service pinged every 5 minutes by `.github/workflows/keep-warm.yml`; the frontend's production build points at it through `VITE_API_BASE` in `frontend/.env.production`. The README "Live demo" paragraph still says chat needs a local backend, which predates the Cloud Run setup (inferred from the keep-warm workflow and the latest commit "Add free keep-warm ping so the backend rarely cold-starts (#8)").

## Current status (per README)
- Corpus: 20 tickers, 75 filings, 2,079 chunks (`config.TICKERS`, `data/processed/`).
- Retrieval: reranked Recall@5 0.638, MRR 0.477 on a 47-question golden set (per README).
- Faithfulness: 3 of 3 live-verified signals fully supported (n=3, per README).
- Backtest: 48.44% hit rate on 64 directional signals, consistent with chance (per README).
- Multi-agent debate: not better than single LLM on this data (`docs/multi_agent_comparison.md`).
- `toyapp/`, `docker-compose.yml` and `k8s/` (only `.gitkeep`) are dormant (README Known limitations; `k8s/` is empty in this checkout).
