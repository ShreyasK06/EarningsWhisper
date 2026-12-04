import pytest

import config
from src.agents import arbiter as ab
from src.agents import market as mk
from src.agents import orchestrator as orch
from src.agents import skeptic as sk
from src.agents.schemas import ClaimAudit, MarketView, SkepticReport
from src.generation.schema import Signal
from tests.agents.helpers import CHUNKS, FakeClient, arg, claim

PRICE = {"as_of": "2026-06-09", "last_close": 100.0, "ret_5d": 0.01, "ret_21d": 0.12, "ret_63d": 0.2,
         "pct_from_52w_high": -0.01, "pct_from_52w_low": 0.5, "vol_21d_annualized": 0.3,
         "prior_reactions": [{"filed": "2026-03-10", "next_session_return": -0.04}]}


def market_dict(**over):
    d = {"view": "bearish", "thesis": "ran up into the print", "confidence": 0.55,
         "price_points": ["21d return +12.0%"], "claims": [claim().model_dump()]}
    d.update(over)
    return d


class FakeRetriever:
    def gather(self, ticker, fiscal_quarter=None, k_each=3):
        return CHUNKS, ["q1"]


@pytest.fixture
def faked(monkeypatch):
    monkeypatch.setattr(config, "AGENT_BACKENDS", {}, raising=False)
    log = {}

    class Analyst:
        def __init__(self, stance, backend=None):
            self.stance = stance

        def argue(self, label, chunks, opponent=None):
            return arg(self.stance, thesis=f"{self.stance}-{'reb' if opponent else 'open'}")

    class Market:
        fail = False

        def __init__(self, backend=None):
            pass

        def view(self, label, chunks, price_text):
            log["price_text"] = price_text
            if Market.fail:
                raise RuntimeError("boom")
            return MarketView(**market_dict())

    class Skeptic:
        def __init__(self, backend=None):
            pass

        def audit(self, bull, bear, chunks, market=None):
            log["audit_market"] = market
            return SkepticReport(audits=[ClaimAudit(side="bull", index=0, chunk_id="c1",
                                                    chunk_exists=True, span_found=True)])

    class Arbiter:
        def __init__(self, backend=None):
            pass

        def decide(self, ticker, bull, bear, report, market=None):
            log["decide_market"] = market
            return Signal(ticker=ticker, signal="neutral", confidence=0.5, reasoning="r",
                          supporting_claims=[claim()])

    monkeypatch.setattr(orch, "AnalystAgent", Analyst)
    monkeypatch.setattr(orch, "MarketExpertAgent", Market)
    monkeypatch.setattr(orch, "SkepticAgent", Skeptic)
    monkeypatch.setattr(orch, "ArbiterAgent", Arbiter)
    log["Market"] = Market
    return log


def test_panel_passes_market_view_to_skeptic_and_supervisor(faked):
    sig, chunks, trace = orch.run_panel("AAPL", "2026Q2", retriever=FakeRetriever(), price_context=PRICE)
    assert trace.market is not None and trace.market.view == "bearish"
    assert faked["audit_market"] is trace.market and faked["decide_market"] is trace.market
    assert trace.price_context == PRICE and "+12.0%" in faked["price_text"]
    assert trace.bull_rebuttal is not None and trace.bear_rebuttal is not None  # default rounds=2
    assert chunks == CHUNKS and sig.signal == "neutral"


def test_panel_degrades_to_two_analysts_when_market_expert_fails(faked):
    faked["Market"].fail = True
    sig, _, trace = orch.run_panel("AAPL", "2026Q2", retriever=FakeRetriever(), price_context=PRICE)
    assert trace.market is None and faked["audit_market"] is None and faked["decide_market"] is None
    assert sig.signal == "neutral"


def test_market_expert_validates_and_retries(monkeypatch):
    fake = FakeClient({"view": "maybe", "thesis": "t", "confidence": 0.5}, market_dict())
    monkeypatch.setattr(mk, "get_client", lambda backend=None: fake)
    out = mk.MarketExpertAgent().view("AAPL", CHUNKS, "Price data as of 2026-06-09")
    assert out.view == "bearish" and len(fake.calls) == 2
    assert "PRICE DATA" in fake.calls[0][1] and "Price data as of" in fake.calls[0][1]
    assert "failed validation" in fake.calls[1][1]
    assert "neither bull nor bear" in mk.SYSTEM


def test_skeptic_audits_market_quotes_deterministically():
    bad = MarketView(**market_dict(claims=[claim("totally invented quote about guidance", "c1").model_dump()]))
    rep = sk.SkepticAgent(use_llm=False).audit(arg("bull"), arg("bear", claims=[claim("margins to compress next quarter", "c2")]),
                                               CHUNKS, market=bad)
    market_audits = [a for a in rep.audits if a.side == "market"]
    assert len(market_audits) == 1 and not market_audits[0].verified
    assert rep.verified_claims("market", bad) == []


def test_supervisor_sees_market_view_and_may_cite_verified_market_quotes(monkeypatch):
    market = MarketView(**market_dict(claims=[claim("Revenue grew 20% year over year", "c1").model_dump()]))
    report = SkepticReport(audits=[
        ClaimAudit(side="bull", index=0, chunk_id="c1", chunk_exists=True, span_found=True),
        ClaimAudit(side="bear", index=0, chunk_id="c1", chunk_exists=True, span_found=True),
        ClaimAudit(side="market", index=0, chunk_id="c1", chunk_exists=True, span_found=True),
    ])
    reply = {"signal": "neutral", "confidence": 0.5, "reasoning": "r",
             "supporting_claims": [claim("Revenue grew 20% year over year", "c1").model_dump()]}
    fake = FakeClient(reply)
    monkeypatch.setattr(ab, "get_client", lambda backend=None: fake)
    sig = ab.ArbiterAgent().decide("AAPL", arg("bull"), arg("bear"), report, market=market)
    system, user = fake.calls[0]
    assert "MARKET EXPERT view: bearish" in user and "21d return +12.0%" in user
    assert "MARKET EXPERT view is included" in system and "Do NOT mention the" in system
    assert sig.supporting_claims[0].chunk_id == "c1"


def test_supervisor_without_market_is_unchanged(monkeypatch):
    report = SkepticReport(audits=[ClaimAudit(side="bull", index=0, chunk_id="c1", chunk_exists=True, span_found=True)])
    reply = {"signal": "neutral", "confidence": 0.5, "reasoning": "r", "supporting_claims": [claim().model_dump()]}
    fake = FakeClient(reply)
    monkeypatch.setattr(ab, "get_client", lambda backend=None: fake)
    ab.ArbiterAgent().decide("AAPL", arg("bull"), arg("bear"), report)
    system, user = fake.calls[0]
    assert system == ab.SYSTEM and "MARKET EXPERT" not in user
