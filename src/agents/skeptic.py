"""Skeptic agent: audits every citation both analysts make.

Stage 1 is deterministic and free: the chunk must exist in the retrieved set
and the quoted span must appear in it (whitespace/case-insensitive, with a
token-overlap fallback for light paraphrase). Stage 2 asks an LLM whether the
quote actually supports the thesis it is attached to, only for claims that
passed stage 1.
"""
import re

from src.agents.schemas import Argument, ClaimAudit, LLMVerdicts, MarketView, SkepticReport
from src.generation.llm_client import get_client

OVERLAP_THRESHOLD = 0.9

SYSTEM = """You are a skeptical fact-checker. For each numbered claim, decide whether the
quoted span genuinely supports the thesis it is cited for, or whether it is
taken out of context, is about something else, or says the opposite.
Be strict but fair. Return a verdict for every claim."""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _tokens(text: str) -> list[str]:
    # strip sentence punctuation so "cloud." in the chunk matches "cloud" in the quote
    return [t for t in (m.strip(".") for m in re.findall(r"[a-z0-9$%.]+", text.lower())) if t]


def span_in_chunk(span: str, chunk_text: str) -> bool:
    if not _norm(span):
        return False  # an empty quote is trivially "contained" and must not verify
    if _norm(span) in _norm(chunk_text):
        return True
    span_tokens = _tokens(span)
    if len(span_tokens) < 4:
        return False
    chunk_tokens = set(_tokens(chunk_text))
    return sum(t in chunk_tokens for t in span_tokens) / len(span_tokens) >= OVERLAP_THRESHOLD


class SkepticAgent:
    def __init__(self, backend: str | None = None, use_llm: bool = True):
        self.backend = backend
        self.use_llm = use_llm

    def audit(self, bull: Argument, bear: Argument, chunks: list[dict],
              market: MarketView | None = None) -> SkepticReport:
        """Audit every cited quote. `market`, when given, is audited the same
        way (its price points are not quotes and are not checked here)."""
        by_id = {c["chunk_id"]: c["text"] for c in chunks}
        sides = {"bull": bull, "bear": bear}
        if market is not None:
            sides["market"] = market
        audits: list[ClaimAudit] = []
        for side, arg in sides.items():
            for i, claim in enumerate(arg.claims):
                text = by_id.get(claim.chunk_id)
                audits.append(ClaimAudit(
                    side=side, index=i, chunk_id=claim.chunk_id,
                    chunk_exists=text is not None,
                    span_found=text is not None and span_in_chunk(claim.text, text),
                ))
        if self.use_llm:
            self._llm_pass(sides, audits)
        return SkepticReport(audits=audits)

    def _llm_pass(self, args: dict, audits: list[ClaimAudit]) -> None:
        pending = [a for a in audits if a.chunk_exists and a.span_found]
        if not pending:
            return
        lines = []
        for a in pending:
            arg = args[a.side]
            lines.append(
                f"[{a.side} #{a.index}] thesis: {arg.thesis}\n"
                f"  quote ({a.chunk_id}): {arg.claims[a.index].text}"
            )
        try:
            raw = get_client(self.backend).structured_call(
                SYSTEM, "\n\n".join(lines), LLMVerdicts.model_json_schema()
            )
            verdicts = LLMVerdicts(**raw).verdicts
        except Exception:
            return  # leave supports=None: deterministic result stands
        lookup = {(v.side, v.index): v for v in verdicts}
        for a in pending:
            v = lookup.get((a.side, a.index))
            if v is not None:
                a.supports, a.reason = v.supports, v.reason
