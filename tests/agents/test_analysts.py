import pytest

from src.agents import analysts as an
from tests.agents.helpers import CHUNKS, FakeClient, arg, arg_dict


def test_stance_forced(monkeypatch):
    d = arg_dict()
    d["stance"] = "bear"  # model lies about its side
    monkeypatch.setattr(an, "get_client", lambda backend=None: FakeClient(d))
    assert an.AnalystAgent("bull").argue("AAPL", CHUNKS).stance == "bull"


def test_system_prompt_per_stance(monkeypatch):
    fake = FakeClient(arg_dict())
    monkeypatch.setattr(an, "get_client", lambda backend=None: fake)
    an.AnalystAgent("bear").argue("AAPL", CHUNKS)
    assert "BEAR" in fake.calls[0][0]


def test_retry_once_then_success(monkeypatch):
    fake = FakeClient({"thesis": "t", "confidence": 5, "claims": []}, arg_dict())
    monkeypatch.setattr(an, "get_client", lambda backend=None: fake)
    out = an.AnalystAgent("bull").argue("AAPL", CHUNKS)
    assert out.stance == "bull" and len(fake.calls) == 2
    assert "failed validation" in fake.calls[1][1]


def test_raises_after_third_failure(monkeypatch):
    fake = FakeClient({"thesis": "t"})
    monkeypatch.setattr(an, "get_client", lambda backend=None: fake)
    with pytest.raises(Exception):
        an.AnalystAgent("bull").argue("AAPL", CHUNKS)
    assert len(fake.calls) == 3


def test_system_prompts_require_claims():
    assert "REQUIRED" in an.SYSTEMS["bull"] and "REQUIRED" in an.SYSTEMS["bear"]


def test_rebuttal_prompt_includes_opponent_thesis(monkeypatch):
    fake = FakeClient(arg_dict())
    monkeypatch.setattr(an, "get_client", lambda backend=None: fake)
    an.AnalystAgent("bull").argue("AAPL", CHUNKS, opponent=arg("bear", thesis="margins will compress"))
    assert "margins will compress" in fake.calls[0][1]
    assert "opponent" in fake.calls[0][1]


def test_no_opponent_no_rebuttal_text(monkeypatch):
    fake = FakeClient(arg_dict())
    monkeypatch.setattr(an, "get_client", lambda backend=None: fake)
    an.AnalystAgent("bull").argue("AAPL", CHUNKS)
    assert "opponent" not in fake.calls[0][1]
