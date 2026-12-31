# How to run

Commands as the README and scripts define them.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; macOS/Linux: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## Env vars (names only)
| Variable | Purpose (`config.py`, `.env.example`, `api/guards.py`) |
|---|---|
| `LLM_BACKEND` | `gemini` (default) or `claude` |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Gemini backend |
| `ANTHROPIC_API_KEY`, `CLAUDE_MODEL`, `CLAUDE_EFFORT`, `ANTHROPIC_BUDGET_USD` | Claude backend and spend cap |
| `AGENT_RETRIEVER_BACKEND`, `AGENT_BULL_BACKEND`, `AGENT_BEAR_BACKEND`, `AGENT_SKEPTIC_BACKEND`, `AGENT_ARBITER_BACKEND` | Per-agent backend override |
| `QDRANT_PATH`, `QDRANT_HOST`, `QDRANT_PORT` | Vector store location |
| `EMBED_MODEL` | Embedding model name |
| `SEC_EDGAR_COMPANY_NAME`, `SEC_EDGAR_EMAIL` | EDGAR User-Agent |
| `RATE_LIMIT_PER_IP`, `RATE_LIMIT_WINDOW_SECONDS`, `RATE_LIMIT_DAILY_CAP`, `RATE_LIMIT_PANEL_PER_IP`, `RATE_LIMIT_PANEL_DAILY_CAP` | API guards |
| `VITE_API_BASE`, `VITE_FIREBASE_*` | Frontend build (`frontend/.env.example`) |
| `PROJECT_ID`, `REGION`, `SERVICE`, `BILLING_ACCOUNT` | Cloud Run deploy script |
| `HF_TOKEN` | Hugging Face Spaces deploy script |

## Pipeline
```bash
python scripts/ingest_all.py --tickers AAPL MSFT NVDA AMZN GOOGL --quarters 2   # starter corpus
python scripts/ingest_all.py --quarters 4                                       # full 20-ticker corpus
python scripts/evaluate.py
python scripts/eval_sweep.py
python scripts/run_signal.py AAPL --quarter 2026Q2
python scripts/backtest.py
python scripts/compare_pipelines.py            # --limit 3 --judge-n 2 for a cheap smoke run
python scripts/build_price_context.py
LLM_BACKEND=claude python scripts/precompute_panels.py [TICKER ...]   # --force to redo
```

## Tests
`pytest` is in `requirements.txt`; tests live in `tests/` (agents, api, backtest, eval, generation, ingestion, retrieval). Run `pytest` from the repo root (inferred; no test command is spelled out in the README).

## Product layer
```bash
uvicorn api.main:app --reload --port 8000
cd frontend && npm install && npm run dev      # http://localhost:5173
npm run build | npm run lint | npm run preview
```

## Deploy
- Frontend: `.github/workflows/deploy-pages.yml` builds `frontend/` (Node 20) and deploys to GitHub Pages on pushes to `main` touching `frontend/**` or the workflow. Changes to `wiki/` do not trigger it.
- Backend, Cloud Run: `gcloud auth login`, export `PROJECT_ID` and `ANTHROPIC_API_KEY`, then `bash scripts/deploy_cloud_run.sh` (Secret Manager, 2 GiB, scale to zero, max 2 instances).
- Backend, HF Spaces (needs PRO): export `HF_TOKEN` and `ANTHROPIC_API_KEY`, `python scripts/deploy_hf_space.py --dry-run`, then without `--dry-run`.
- `.github/workflows/keep-warm.yml` pings the Cloud Run `/tickers` every 5 minutes.
- Container: `Dockerfile` (python 3.11-slim, CPU torch, models baked in, offline HF flags, port 7860 by default).
