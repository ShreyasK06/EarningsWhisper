"""Typed messages passed between the debate agents."""
from typing import Literal

from pydantic import BaseModel, Field

from src.generation.schema import Signal, SupportingClaim


class Argument(BaseModel):
    """One analyst's case for a direction, built only from retrieved chunks."""

    stance: Literal["bull", "bear"]
    thesis: str
    confidence: float = Field(ge=0.0, le=1.0)
    claims: list[SupportingClaim] = Field(min_length=1)


class ClaimAudit(BaseModel):
    """Skeptic verdict on a single cited claim."""

    side: Literal["bull", "bear"]
    index: int
    chunk_id: str
    chunk_exists: bool
    span_found: bool  # deterministic: quoted text really appears in that chunk
    supports: bool | None = None  # LLM judgment; None if not reached
    reason: str = ""

    @property
    def verified(self) -> bool:
        return self.chunk_exists and self.span_found and self.supports is not False


class LLMVerdict(BaseModel):
    side: Literal["bull", "bear"]
    index: int
    supports: bool
    reason: str = ""


class LLMVerdicts(BaseModel):
    verdicts: list[LLMVerdict]


class SkepticReport(BaseModel):
    audits: list[ClaimAudit]

    def verified_claims(self, side: str, argument: Argument) -> list[SupportingClaim]:
        ok = {a.index for a in self.audits if a.side == side and a.verified}
        return [c for i, c in enumerate(argument.claims) if i in ok]

    def rate(self, side: str) -> float:
        mine = [a for a in self.audits if a.side == side]
        return sum(a.verified for a in mine) / len(mine) if mine else 0.0


class DebateTrace(BaseModel):
    """Everything the debate produced, kept for evaluation and the UI."""

    ticker: str
    fiscal_quarter: str | None
    queries: list[str]
    chunk_ids: list[str]
    bull: Argument
    bear: Argument
    bull_rebuttal: Argument | None = None
    bear_rebuttal: Argument | None = None
    skeptic: SkepticReport
    signal: Signal
