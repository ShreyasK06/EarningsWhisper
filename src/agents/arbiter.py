"""Arbiter agent: weighs the audited debate and emits the final Signal.

The arbiter only ever sees claims the skeptic verified, and its output is
re-filtered so the final signal cannot cite anything unverified.
"""
from src.agents.schemas import Argument, MarketView, SkepticReport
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


MARKET_RULES = """
- A MARKET EXPERT view is included. It speaks to expectations (what the stock
  already reflects), not to the company's fundamentals. Use it to judge how
  surprising the verified evidence is, not as a third fundamental argument. Its
  price points are facts from price data, not filing quotes.
- `reasoning` may state price context in plain words (for example that the
  stock rose in the month before the release), but must still not mention the
  debate, the panel, or any agent.
"""


def _render_market(market: MarketView, verified: list[SupportingClaim], rate: float) -> str:
    points = "\n".join(f"  - {p}" for p in market.price_points) or "  (none)"
    quotes = "\n".join(f'  - ({c.chunk_id} | {c.section}) "{c.text}"' for c in verified) or "  (none verified)"
    audit = f", quote verification rate {rate:.0%}" if market.claims else ""
    return (f"MARKET EXPERT view: {market.view} (confidence {market.confidence:.2f}{audit}): {market.thesis}\n"
            f" price data relied on:\n{points}\n verified filing quotes:\n{quotes}")


def _render(arg: Argument, verified: list[SupportingClaim], rate: float) -> str:
    ev = "\n".join(f'  - ({c.chunk_id} | {c.section}) "{c.text}"' for c in verified) or "  (none verified)"
    return (f"{arg.stance.upper()} thesis (confidence {arg.confidence:.2f}, "
            f"verification rate {rate:.0%}): {arg.thesis}\n{ev}")


class ArbiterAgent:
    def __init__(self, backend: str | None = None):
        self.backend = backend

    def decide(self, ticker: str, bull: Argument, bear: Argument, report: SkepticReport,
               market: MarketView | None = None) -> Signal:
        bull_v = report.verified_claims("bull", bull)
        bear_v = report.verified_claims("bear", bear)
        market_v = report.verified_claims("market", market) if market is not None else []
        pool = {(c.chunk_id, c.text): c for c in bull_v + bear_v + market_v}
        if not pool:
            raise ValueError(f"no verified evidence for {ticker}: every citation failed audit")

        prompt = (f"Ticker: {ticker}\n\n"
                  f"{_render(bull, bull_v, report.rate('bull'))}\n\n"
                  f"{_render(bear, bear_v, report.rate('bear'))}")
        system = SYSTEM
        if market is not None:
            prompt += f"\n\n{_render_market(market, market_v, report.rate('market'))}"
            system = SYSTEM + MARKET_RULES
        client = get_client(self.backend)
        schema = Signal.model_json_schema()
        last_err = None
        for _ in range(2):
            raw = client.structured_call(system, prompt, schema)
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
