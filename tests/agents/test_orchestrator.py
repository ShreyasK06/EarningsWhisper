import pytest

import config
from src.agents import orchestrator as orch
from src.agents.schemas import ClaimAudit, SkepticReport
from src.generation.schema import Signal
from tests.agents.helpers import CHUNKS, arg, claim


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def gather(self, ticker, fiscal_quarter=None, k_each=3):
        return self.chunks, ["q1", "q2"]


@pytest.fixture
def faked(monkeypatch):
    monkeypatch.setattr(config, "AGENT_BACKENDS", {}, raising=False)
    log = {"argue": []}

    class Analyst:
        def __init__(self, stance, backend=None):
            self.stance = stance

        def argue(self, label, chunks, opponent=None):
            log["argue"].append((self.stance, opponent is not None))
            t = f"{self.stance}-{'reb' if opponent else 'open'}"
            return arg(self.stance, thesis=t)

    class Skeptic:
        def __init__(self, backend=None):
            pass

        def audit(self, bull, bear, chunks):
            log["audited"] = (bull.thesis, bear.thesis)
            return SkepticReport(audits=[ClaimAudit(side="bull", index=0, chunk_id="c1",
                                                    chunk_exists=True, span_found=True)])

    class Arbiter:
        def __init__(self, backend=None):
            pass

        def decide(self, ticker, bull, bear, report):
            return Signal(ticker=ticker, signal="neutral", confidence=0.5, reasoning="r",
                          supporting_claims=[claim()])

    monkeypatch.setattr(orch, "AnalystAgent", Analyst)
    monkeypatch.setattr(orch, "SkepticAgent", Skeptic)
    monkeypatch.setattr(orch, "ArbiterAgent", Arbiter)
    return log


def test_one_round(faked):
    sig, chunks, trace = orch.run_debate("AAPL", "Q1", rounds=1, retriever=FakeRetriever(CHUNKS))
    assert trace.bull_rebuttal is None and trace.bear_rebuttal is None
    assert faked["audited"] == ("bull-open", "bear-open")
    assert sorted(faked["argue"]) == [("bear", False), ("bull", False)]
    assert sig.signal == "neutral" and chunks == CHUNKS


def test_two_rounds(faked):
    sig, _, trace = orch.run_debate("AAPL", "Q1", rounds=2, retriever=FakeRetriever(CHUNKS))
    assert trace.bull.thesis == "bull-open" and trace.bull_rebuttal.thesis == "bull-reb"
    assert trace.bear_rebuttal.thesis == "bear-reb"
    assert faked["audited"] == ("bull-reb", "bear-reb")


def test_trace_fields(faked):
    sig, _, trace = orch.run_debate("AAPL", "Q1", rounds=1, retriever=FakeRetriever(CHUNKS))
    assert trace.ticker == "AAPL" and trace.fiscal_quarter == "Q1"
    assert trace.queries == ["q1", "q2"]
    assert trace.chunk_ids == ["c1", "c2"]
    assert trace.signal == sig


def test_empty_retrieval_raises(faked):
    with pytest.raises(ValueError, match="no chunks"):
        orch.run_debate("AAPL", retriever=FakeRetriever([]))
