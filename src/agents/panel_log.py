"""Turns a PanelTrace into the JSON debate log the UI renders, and stores
precomputed panel runs (data/panels.json, keyed "TICKER|FISCAL_QUARTER").

Called by api/main.py (live and precomputed panel replies) and by
scripts/precompute_panels.py. Reads a PanelTrace, writes plain JSON.
"""
import json
from pathlib import Path

from src.agents.market_data import context_key
from src.agents.schemas import Argument, MarketView, PanelTrace

ROOT = Path(__file__).resolve().parents[2]
PANELS_PATH = ROOT / "data" / "panels.json"


def _claims(side: str, arg: Argument | MarketView | None, trace: PanelTrace, audited: bool) -> list[dict]:
    """Claims with the skeptic's verdict. The skeptic audited the FINAL
    arguments (rebuttals when there were any), so only those carry a verdict."""
    if arg is None:
        return []
    verdicts = {a.index: a for a in trace.skeptic.audits if a.side == side} if audited else {}
    out = []
    for i, c in enumerate(arg.claims):
        a = verdicts.get(i)
        out.append({
            "text": c.text, "chunk_id": c.chunk_id, "section": c.section,
            "verified": None if a is None else bool(a.verified),
            "reason": None if a is None else a.reason,
        })
    return out


def _agent(side: str, label: str, opening, rebuttal, trace: PanelTrace) -> dict:
    final = rebuttal or opening
    return {
        "id": side, "label": label,
        "opening": {"thesis": opening.thesis, "confidence": opening.confidence,
                    "claims": _claims(side, opening, trace, audited=rebuttal is None)},
        "rebuttal": None if rebuttal is None else {
            "thesis": rebuttal.thesis, "confidence": rebuttal.confidence,
            "claims": _claims(side, rebuttal, trace, audited=True)},
        "verification_rate": trace.skeptic.rate(side) if final.claims else None,
    }


def build_log(trace: PanelTrace) -> dict:
    agents = [
        _agent("bull", "Optimist", trace.bull, trace.bull_rebuttal, trace),
        _agent("bear", "Pessimist", trace.bear, trace.bear_rebuttal, trace),
    ]
    market = None
    if trace.market is not None:
        m = trace.market
        market = {"id": "market", "label": "Market expert", "view": m.view, "thesis": m.thesis,
                  "confidence": m.confidence, "price_points": m.price_points,
                  "claims": _claims("market", m, trace, audited=True),
                  "verification_rate": trace.skeptic.rate("market") if m.claims else None}
    return {
        "ticker": trace.ticker, "fiscal_quarter": trace.fiscal_quarter,
        "queries": trace.queries, "chunks_retrieved": len(trace.chunk_ids),
        "agents": agents, "market": market, "price_context": trace.price_context,
        "skeptic": {"total": len(trace.skeptic.audits),
                    "verified": sum(1 for a in trace.skeptic.audits if a.verified)},
        "supervisor": {"signal": trace.signal.signal, "confidence": trace.signal.confidence,
                       "reasoning": trace.signal.reasoning},
    }


def load_panel(ticker: str, fiscal_quarter: str | None, path: Path | None = None) -> dict | None:
    path = path or PANELS_PATH
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get(context_key(ticker, fiscal_quarter))


def save_panel(ticker: str, fiscal_quarter: str | None, signal: dict, log: dict, path: Path | None = None) -> None:
    path = path or PANELS_PATH
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[context_key(ticker, fiscal_quarter)] = {"signal": signal, "log": log}
    path.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
