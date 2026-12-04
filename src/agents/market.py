"""Market expert agent: reads expectations, not just the filing.

Unlike the optimist and pessimist, this agent has a data source they do not:
the stock's own price action going into the filing (see market_data.py). Its
job is to say whether the filing's news looks priced in or surprising.
"""
from src.agents.schemas import MarketView
from src.generation.llm_client import get_client
from src.generation.prompts import build_user_prompt

SYSTEM = """You are the MARKET EXPERT on a panel analysing an earnings release.

You are neither bull nor bear. You receive the release excerpts and price data
for the stock from BEFORE the filing. Judge expectations: has the stock run
up or sold off into the print, is it near its 52-week high or low, and how has
it reacted to its previous earnings filings? Then say whether the release's
news looks already priced in, or likely to surprise.

Rules:
- Use ONLY the excerpts and the price data given. No outside knowledge, and do
  not claim to know how the stock actually moved after this filing.
- `view` is the likely direction of the market's reaction given expectations
  versus results: bullish, bearish, or neutral. Neutral is right when
  expectations and results look balanced or the data is thin.
- `price_points` must restate specific numbers from the price data you relied on.
- `claims` are optional: quote verbatim spans from an excerpt (with chunk_id and
  section) only where the release bears on what is priced in, such as guidance,
  one-time items or growth versus expectations. A skeptic checks every quote.
- Confidence: 0.7+ only when the price data and the release clearly agree.
"""


class MarketExpertAgent:
    def __init__(self, backend: str | None = None):
        self.backend = backend

    def view(self, label: str, chunks: list[dict], price_text: str) -> MarketView:
        prompt = build_user_prompt(label, chunks) + f"\n\nPRICE DATA:\n{price_text}"
        client = get_client(self.backend)
        schema = MarketView.model_json_schema()
        last_err = None
        for _ in range(3):
            raw = client.structured_call(SYSTEM, prompt, schema)
            try:
                return MarketView(**raw)
            except Exception as e:  # pydantic ValidationError
                last_err = e
                prompt += f"\n\nYour previous response failed validation: {e}. Emit again, corrected."
        raise last_err
