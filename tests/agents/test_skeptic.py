import pytest

from src.agents import skeptic as sk
from src.agents.schemas import ClaimAudit, SkepticReport
from tests.agents.helpers import CHUNKS, FakeClient, arg, claim

TEXT = "Revenue grew 20% year over year, driven by cloud."


def test_span_exact():
    assert sk.span_in_chunk("Revenue grew 20% year over year", TEXT)


def test_span_whitespace_and_case():
    assert sk.span_in_chunk("REVENUE   grew\n20%  year over   year", TEXT)


def test_span_token_overlap():
    # reordered/lightly paraphrased but every token present
    assert sk.span_in_chunk("cloud driven revenue grew 20% year over year", TEXT)


def test_span_token_overlap_below_threshold():
    assert not sk.span_in_chunk("revenue collapsed 40% because of litigation costs", TEXT)


def test_span_too_short_no_fallback():
    assert not sk.span_in_chunk("cloud margin", TEXT)


def test_span_empty_not_found():
    assert not sk.span_in_chunk("", TEXT)
    assert not sk.span_in_chunk("   ", TEXT)


def test_audit_nonexistent_chunk_and_fabricated_quote():
    bull = arg("bull", claims=[claim(chunk_id="missing"), claim(text="Profits tripled on one-off gains", chunk_id="c1")])
    bear = arg("bear", claims=[claim(text="margins to compress next quarter", chunk_id="c2")])
    report = sk.SkepticAgent(use_llm=False).audit(bull, bear, CHUNKS)
    a = report.audits
    assert not a[0].chunk_exists and not a[0].verified
    assert a[1].chunk_exists and not a[1].span_found and not a[1].verified
    assert a[2].verified and a[2].side == "bear"
    assert report.verified_claims("bull", bull) == []
    assert report.rate("bull") == 0.0 and report.rate("bear") == 1.0


def test_use_llm_false_never_calls_client(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("client used")
    monkeypatch.setattr(sk, "get_client", boom)
    rep = sk.SkepticAgent(use_llm=False).audit(arg("bull"), arg("bear", claims=[claim("margins to compress next quarter", "c2")]), CHUNKS)
    assert all(x.supports is None for x in rep.audits)


def test_llm_can_veto(monkeypatch):
    fake = FakeClient({"verdicts": [
        {"side": "bull", "index": 0, "supports": False, "reason": "out of context"},
        {"side": "bear", "index": 0, "supports": True},
    ]})
    monkeypatch.setattr(sk, "get_client", lambda backend=None: fake)
    bull, bear = arg("bull"), arg("bear", claims=[claim("margins to compress next quarter", "c2")])
    rep = sk.SkepticAgent().audit(bull, bear, CHUNKS)
    assert not rep.audits[0].verified and rep.audits[0].reason == "out of context"
    assert rep.audits[1].verified
    assert rep.verified_claims("bull", bull) == []


def test_llm_only_sees_deterministically_passing_claims(monkeypatch):
    fake = FakeClient({"verdicts": []})
    monkeypatch.setattr(sk, "get_client", lambda backend=None: fake)
    bull = arg("bull", claims=[claim(chunk_id="missing")])
    sk.SkepticAgent().audit(bull, arg("bear", claims=[claim(chunk_id="missing")]), CHUNKS)
    assert fake.calls == []  # nothing pending -> no call


@pytest.mark.parametrize("resp", [RuntimeError("down"), {"verdicts": "garbage"}])
def test_llm_failure_keeps_deterministic_result(monkeypatch, resp):
    monkeypatch.setattr(sk, "get_client", lambda backend=None: FakeClient(resp))
    rep = sk.SkepticAgent().audit(arg("bull"), arg("bear", claims=[claim("margins to compress next quarter", "c2")]), CHUNKS)
    assert all(a.supports is None and a.verified for a in rep.audits)


def test_report_verified_claims_and_rate():
    a = arg("bull", claims=[claim("a", "c1"), claim("b", "c1"), claim("c", "c1")])
    report = SkepticReport(audits=[
        ClaimAudit(side="bull", index=0, chunk_id="c1", chunk_exists=True, span_found=True),
        ClaimAudit(side="bull", index=1, chunk_id="c1", chunk_exists=True, span_found=True, supports=False),
        ClaimAudit(side="bull", index=2, chunk_id="c1", chunk_exists=True, span_found=False),
        ClaimAudit(side="bear", index=0, chunk_id="c1", chunk_exists=True, span_found=True, supports=True),
    ])
    assert [c.text for c in report.verified_claims("bull", a)] == ["a"]
    assert report.rate("bull") == pytest.approx(1 / 3)
    assert report.rate("bear") == 1.0
    assert SkepticReport(audits=[]).rate("bull") == 0.0
