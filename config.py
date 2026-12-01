"""Central settings, loaded from .env (or the environment)."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

LLM_BACKEND = os.environ.get("LLM_BACKEND", "gemini")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
# Haiku 5.5 is ~20x cheaper than Sonnet 5.5 per token; stretch the credit with it
# and spend on a bigger model only where an agent opts in (see AGENT_*_BACKEND).
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL") or "claude-haiku-5-5"  # empty value falls back too
CLAUDE_EFFORT = os.environ.get("CLAUDE_EFFORT") or "low"  # thinking depth = output tokens = money
# Hard cap on cumulative Claude spend. Set below the real credit so estimation
# error can't overrun it; 0 disables the cap.
ANTHROPIC_BUDGET_USD = float(os.environ.get("ANTHROPIC_BUDGET_USD") or "4.0")

AGENT_NAMES = ("retriever", "bull", "bear", "skeptic", "arbiter")


def _agent_backends(env) -> dict[str, str]:
    """Per-agent LLM backend overrides from AGENT_<NAME>_BACKEND env vars.

    Only agents whose variable is set and non-empty are included; the rest
    fall back to LLM_BACKEND.
    """
    backends = {}
    for name in AGENT_NAMES:
        value = (env.get(f"AGENT_{name.upper()}_BACKEND") or "").strip()
        if value:
            backends[name] = value
    return backends


AGENT_BACKENDS = _agent_backends(os.environ)

TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "HD", "PG", "KO",
    "DIS", "NFLX", "CRM", "ORCL", "AVGO",
]

# Qdrant: local on-disk mode by default (no server needed). Set QDRANT_HOST
# to point at a real Qdrant server instead (e.g. once Docker is available).
QDRANT_PATH = os.environ.get("QDRANT_PATH", str(ROOT / "qdrant_data"))
QDRANT_HOST = os.environ.get("QDRANT_HOST", "")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))

EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# SEC EDGAR requires a descriptive User-Agent identifying the requester.
SEC_EDGAR_COMPANY_NAME = os.environ.get("SEC_EDGAR_COMPANY_NAME", "EarningsWhisper Research")
SEC_EDGAR_EMAIL = os.environ.get("SEC_EDGAR_EMAIL", "svk6639@psu.edu")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
GOLDEN_DIR = DATA_DIR / "golden"
