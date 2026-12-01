import pytest

from src.agents import arbiter as ab
from src.agents.schemas import ClaimAudit, SkepticReport
from tests.agents.helpers import FakeClient, arg, claim

GOOD = claim("Revenue grew 20%", "c1")
BAD = claim("fabricated", "c1")


def report(bull_ok=(True, False), bear_ok=()):
    audits = [ClaimAudit(side="bull", index=i, chunk_id="c1", chunk_exists=True, span_found=ok)
              for i, ok in enumerate(bull_ok)]
    audits += [ClaimAudit(side="bear", index=i, chunk_id="c2", chunk_exists=True, span_found=ok)
               for i, ok in enumerate(bear_ok)]
    return SkepticReport(audits=audits)


def sig(claims, ticker="WRONG", **kw):
    return {"ticker": ticker, "signal": "bullish", "confidence": 0.7, "reasoning": "r",
            "supporting_claims": [c.model_dump() for c in claims], **kw}


def run(monkeypatch, client, rep=None, bull=None):
    monkeypatch.setattr(ab, "get_client", lambda backend=None: client)
    bull = bull or arg("bull", claims=[GOOD, BAD])
    return ab.ArbiterAgent().decide("AAPL", bull, arg("bear", claims=[claim("x", "c2")]), rep or report())


def test_raises_without_verified_evidence(monkeypatch):
    client = FakeClient(sig([GOOD]))
    with pytest.raises(ValueError, match="no verified evidence"):
        run(monkeypatch, client, rep=report(bull_ok=(False, False), bear_ok=(False,)))
    assert client.calls == []


def test_filters_to_verified_pool_and_forces_ticker(monkeypatch):
    out = run(monkeypatch, FakeClient(sig([GOOD, BAD])))
    assert out.ticker == "AAPL"
    assert out.supporting_claims == [GOOD]


def test_falls_back_to_pool_when_nothing_verifiable(monkeypatch):
    out = run(monkeypatch, FakeClient(sig([BAD])))
    assert out.supporting_claims == [GOOD]


def test_prompt_only_contains_verified_evidence(monkeypatch):
    client = FakeClient(sig([GOOD]))
    run(monkeypatch, client)
    prompt = client.calls[0][1]
    assert "Revenue grew 20%" in prompt and "fabricated" not in prompt


def test_retry_on_invalid_output(monkeypatch):
    client = FakeClient({"signal": "bullish"}, sig([GOOD]))
    out = run(monkeypatch, client)
    assert len(client.calls) == 2
    assert "failed validation" in client.calls[1][1]
    assert out.supporting_claims == [GOOD]


def test_raises_after_two_invalid(monkeypatch):
    client = FakeClient({"signal": "bullish"})
    with pytest.raises(Exception):
        run(monkeypatch, client)
    assert len(client.calls) == 2


def test_system_prompt_forbids_debate_meta_language():
    assert "Do NOT mention the" in ab.SYSTEM and "debate itself" in ab.SYSTEM
