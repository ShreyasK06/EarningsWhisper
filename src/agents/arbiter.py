"""Arbiter agent: weighs the audited debate and emits the final Signal.

The arbiter only ever sees claims the skeptic verified, and its output is
re-filtered so the final signal cannot cite anything unverified.
"""
from src.agents.schemas import Argument, SkepticReport
from src.generation.llm_client import get_client
from src.generation.schema import Signal, SupportingClaim

SYSTEM = """You are the arbiter of a bull-vs-bear debate over an earnings release.

You receive each side's thesis and ONLY their skeptic-verified evidence, plus
each side's verification rate (the share of its citations that survived audit).
Rules:
- Decide bullish, bearish, or neutral. Neutral is correct when the verified
  evidence is balanced or thin. Do not manufacture a signal.
- A side whose citations mostly failed audit deserves less weight.
- Confidence: 0.8+ only when verified evidence from several excerpts points one way.
- supporting_claims must be copied from the verified evidence provided.
- `reasoning` must read as a self-contained analysis of the filing. State the
  facts and numbers from the verified evidence directly. Do NOT mention the
  debate itself: no "the bear concedes", no verification or audit rates, no
  "both sides agreed", no "verified points". Do not assert what the release
  omits unless a verified excerpt says so. Keep inference clearly labelled as
  inference.
"""


def _render(arg: Argument, verified: list[SupportingClaim], rate: float) -> str:
    ev = "\n".join(f'  - ({c.chunk_id} | {c.section}) "{c.text}"' for c in verified) or "  (none verified)"
    return (f"{arg.stance.upper()} thesis (confidence {arg.confidence:.2f}, "
            f"verification rate {rate:.0%}): {arg.thesis}\n{ev}")


class ArbiterAgent:
    def __init__(self, backend: str | None = None):
        self.backend = backend

    def decide(self, ticker: str, bull: Argument, bear: Argument, report: SkepticReport) -> Signal:
        bull_v = report.verified_claims("bull", bull)
        bear_v = report.verified_claims("bear", bear)
        pool = {(c.chunk_id, c.text): c for c in bull_v + bear_v}
        if not pool:
            raise ValueError(f"no verified evidence for {ticker}: every citation failed audit")

        prompt = (f"Ticker: {ticker}\n\n"
                  f"{_render(bull, bull_v, report.rate('bull'))}\n\n"
                  f"{_render(bear, bear_v, report.rate('bear'))}")
        client = get_client(self.backend)
        schema = Signal.model_json_schema()
        last_err = None
        for _ in range(2):
            raw = client.structured_call(SYSTEM, prompt, schema)
            raw["ticker"] = ticker
            try:
                sig = Signal(**raw)
            except Exception as e:
                last_err = e
                prompt += f"\n\nYour previous response failed validation: {e}. Emit again, corrected."
                continue
            kept = [c for c in sig.supporting_claims if (c.chunk_id, c.text) in pool]
            if not kept:  # arbiter cited nothing verifiable: fall back to the pool
                kept = list(pool.values())[:3]
            return sig.model_copy(update={"supporting_claims": kept})
        raise last_err
