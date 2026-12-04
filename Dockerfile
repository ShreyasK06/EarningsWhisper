# Backend deploy target: Hugging Face Spaces (Docker SDK). Serves api/main.py
# against the pre-built local Qdrant index already committed under
# qdrant_data/ -- this container never re-runs ingestion (no SEC EDGAR
# fetch, no nltk data needed), it only serves /chat and /tickers.
#
# Unrelated to docker-compose.yml / toyapp/ (an earlier, dormant Docker-first
# attempt targeting a real Qdrant server -- see README's Known limitations).
FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch first. The default PyPI build bundles gigabytes of CUDA
# libraries that Cloud Run can never use; they only slow every cold start.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ api/
COPY src/ src/
COPY config.py .

# Bake the retrieval models into the image (through the project's own loaders, so
# the names can't drift) so a cold start never downloads them from the Hub.
RUN python -c "from src.ingestion.embed import get_model; from sentence_transformers import CrossEncoder; get_model(); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
COPY qdrant_data/ qdrant_data/
# BM25 (hybrid_search's sparse leg) reads data/processed/chunks.jsonl, and
# /chat's latest-quarter lookup globs data/processed/{ticker}_*.json.
COPY data/processed/ data/processed/
# Agent-panel mode: pre-filing price context for the market expert, and the
# precomputed panel runs (instant, free answers for each ticker's latest quarter).
COPY data/price_context.json data/panels.json data/

# Hugging Face Spaces routes traffic to port 7860 by default.
# The models are baked into the image above. Without these, every cold start
# first tries to reach the Hugging Face Hub (and gets rate-limited from shared IPs).
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
