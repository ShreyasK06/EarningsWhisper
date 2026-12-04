"""Chat endpoint bridging the RAG pipeline to the frontend.

Routes each message to either open Q&A (dense retrieval + grounded answer)
or a directional call (the structured signal-generation pipeline).
"""
import json
import sys
import uuid
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config
from api.guards import (
    MAX_MESSAGE_CHARS, MAX_SESSIONS, PANEL_DAILY_CAP, PANEL_PER_IP, BoundedCache, RateLimited,
    RateLimiter, client_ip,
)
from config import TICKERS
from src.agents.orchestrator import run_panel
from src.agents.panel_log import build_log, load_panel
from src.generation.generate import generate_signal
from src.generation.llm_client import get_client
from src.ingestion.chunk import calendar_quarter
from src.retrieval.rerank import reranked_search

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",  # Vite dev server
        "https://shreyask06.github.io",  # GitHub Pages build, talking to a local backend
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = get_client()
sessions: dict[str, list[dict]] = {}  # session_id -> message history, in-memory, capped at MAX_SESSIONS
limiter = RateLimiter()
panel_limiter = RateLimiter(per_ip=PANEL_PER_IP, daily_cap=PANEL_DAILY_CAP)  # live multi-agent runs only
reply_cache = BoundedCache()  # (ticker, normalized message, mode) -> reply, so repeats cost nothing


class ChatRequest(BaseModel):
    session_id: str | None = None
    ticker: str
    message: str
    mode: Literal["single", "multi"] = "single"  # "multi" = agent panel, for decision-type asks only


ROUTER_PROMPT = """Classify the user's message as exactly one word:
"directional" — ONLY a generic ask for a buy/sell take, outlook, signal or
  prediction on the stock, with no specific event, topic or condition attached
  ("should I buy this?", "what's the outlook?", "is it bullish?")
"question" — everything else. That includes any message that names a specific
  event, news item, topic or condition ("what will happen after the hearings?",
  "is it a buy given the tariff refund?", "how will rates affect it?"), and any
  ask for what was said, why, details or comparisons: those need a direct
  answer to the specific thing asked, not a generic signal.
Respond with only the single word."""

# A generic buy/sell ask is short. Longer messages usually carry a specific
# premise ("...after the recent hearings"), so they go to the model router.
FAST_PATH_MAX_WORDS = 8

QA_SYSTEM = """You answer questions about one company's earnings filings (press releases and
prepared remarks), using ONLY the excerpts provided.

- Answer the question that was asked, directly, in your first sentence.
- Cite the chunk_ids you used in brackets, like [AAPL_2026Q3_PreparedRemarks_000].
- If the question is about something the excerpts do not cover (news, hearings,
  legal or regulatory events, outside developments, or a forecast the company did
  not give), say so in one plain sentence and say you cannot predict it. Then
  mention a filing fact ONLY if it genuinely bears on the question (a stated
  risk, guidance, a related disclosure). If nothing bears on it, stop there.
  Never pad the answer with unrelated facts, and never speculate about outside events.
- If the excerpts cover the question only in part, give the part they cover and
  name what is missing.
- Pin down time: fiscal quarters differ across excerpts, so name the quarter
  each figure belongs to.
- This is not investment advice. Keep it short."""

DIRECTIONAL_TRIGGERS = [
    "going to go up", "going to go down", "will it go up",
    "should i buy", "should i sell", "bullish", "bearish",
    "worth buying",
]


def route(message: str) -> str:
    # cheap keyword pass first — skips an LLM call on the obvious cases.
    # Deliberately narrow (full phrases, not bare words like "outlook" or
    # "signal") -- those appear constantly in ordinary grounded Q&A ("what
    # was management's outlook on margins?" is ordinary Q&A, not a buy/sell
    # ask), so a bare-word trigger misrouted them into a directional call.
    lowered = message.lower()
    if len(lowered.split()) <= FAST_PATH_MAX_WORDS and any(t in lowered for t in DIRECTIONAL_TRIGGERS):
        return "directional"
    # ambiguous — let the model decide
    verdict = client.text_call(ROUTER_PROMPT, message).strip().lower()
    return "directional" if "directional" in verdict else "question"


def earlier_questions(history: list[dict], limit: int = 3) -> list[str]:
    """The user's previous questions in this session (excluding the current one,
    which is already the last history entry)."""
    prior = [m["content"] for m in history[:-1] if m.get("role") == "user" and isinstance(m.get("content"), str)]
    return prior[-limit:]


def answer_question(ticker: str, message: str, history: list[dict]) -> tuple[str, list[dict]]:
    """Grounded Q&A. A short follow-up ("and last quarter?") is searched together
    with the previous question so it keeps its topic, and the earlier questions
    are shown to the model so it can resolve what the follow-up refers to."""
    earlier = earlier_questions(history)
    query = f"{earlier[-1]} {message}" if earlier and len(message.split()) < 6 else message
    hits = reranked_search(query, k=8, ticker=ticker)
    context = "\n\n".join(f"[{h['chunk_id']}] {h['text']}" for h in hits)
    convo = ("EARLIER QUESTIONS IN THIS CONVERSATION:\n" + "\n".join(f"- {q}" for q in earlier) + "\n\n") if earlier else ""
    answer = client.text_call(QA_SYSTEM, f"COMPANY: {ticker}\n\nEXCERPTS:\n{context}\n\n{convo}QUESTION:\n{message}")
    return answer, hits


def latest_fiscal_quarter(ticker: str) -> str | None:
    """Most recent ingested fiscal_quarter for `ticker`, by filed_datetime.

    generate_signal(ticker, fiscal_quarter=None) retrieves across every
    ingested quarter for that ticker and blends them into one signal --
    exactly the failure mode this project's own README documents as wrong
    (one signal per filing, not one signal per ticker). Chat has no field
    for the caller to specify a quarter, so default to the latest one.
    """
    latest = None
    for doc_path in config.PROCESSED_DIR.glob(f"{ticker}_*.json"):
        doc = json.loads(doc_path.read_text(encoding="utf-8"))
        if doc["ticker"] != ticker:
            continue
        if latest is None or doc["filed_datetime"] > latest["filed_datetime"]:
            latest = doc
    return calendar_quarter(latest["filing_date"]) if latest else None


def panel_reply(ticker: str, quarter: str | None, ip: str) -> dict | None:
    """Agent-panel reply: a precomputed run when we have one (free, instant),
    otherwise a live run behind its own stricter rate limit. Returns None if
    the live run fails, so the caller falls back to the single agent."""
    pre = load_panel(ticker, quarter)
    if pre is not None:
        return {"type": "signal", "signal": pre["signal"], "panel": pre["log"], "panel_source": "precomputed"}
    try:
        panel_limiter.check(ip)
    except RateLimited as e:
        raise HTTPException(status_code=429, detail=str(e), headers={"Retry-After": str(e.retry_after)})
    try:
        signal, _chunks, trace = run_panel(ticker, quarter)
    except Exception:
        return None
    return {"type": "signal", "signal": signal.model_dump(), "panel": build_log(trace), "panel_source": "live"}


@app.post("/chat")
def chat(req: ChatRequest, request: Request):
    if req.ticker not in TICKERS:
        raise HTTPException(status_code=400, detail=f"Unknown ticker: {req.ticker}")
    if not req.message.strip() or len(req.message) > MAX_MESSAGE_CHARS:
        raise HTTPException(status_code=400, detail=f"Message must be 1-{MAX_MESSAGE_CHARS} characters.")

    cache_key = (req.ticker, " ".join(req.message.lower().split()), req.mode)
    cached = reply_cache.get(cache_key)
    if cached is None:  # only uncached requests can spend API credit
        try:
            limiter.check(client_ip(request.headers, request.client.host if request.client else None))
        except RateLimited as e:
            raise HTTPException(status_code=429, detail=str(e), headers={"Retry-After": str(e.retry_after)})

    session_id = req.session_id or str(uuid.uuid4())
    if session_id not in sessions and len(sessions) >= MAX_SESSIONS:
        sessions.pop(next(iter(sessions)))  # drop the oldest session
    history = sessions.setdefault(session_id, [])
    history.append({"role": "user", "content": req.message})

    if cached is not None:
        reply = {**cached, "session_id": session_id}
    elif route(req.message) == "directional":
        quarter = latest_fiscal_quarter(req.ticker)
        reply = None
        if req.mode == "multi":
            reply = panel_reply(req.ticker, quarter, client_ip(request.headers, request.client.host if request.client else None))
        if reply is None:  # single-agent mode, or the panel failed and we fell back
            signal, _chunks = generate_signal(req.ticker, fiscal_quarter=quarter)
            reply = {"type": "signal", "signal": signal.model_dump()}
        reply["session_id"] = session_id
    else:
        answer, hits = answer_question(req.ticker, req.message, history)
        reply = {
            "type": "answer",
            "session_id": session_id,
            "text": answer,
            "citations": [{"chunk_id": h["chunk_id"], "section": h["section"]} for h in hits],
        }

    if cached is None:
        reply_cache.put(cache_key, {k: v for k, v in reply.items() if k != "session_id"})
    history.append({"role": "assistant", "content": reply})
    return reply


@app.get("/tickers")
def tickers():
    return {"tickers": TICKERS}
