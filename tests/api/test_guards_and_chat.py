import pytest
from fastapi.testclient import TestClient

from api.guards import BoundedCache, RateLimited, RateLimiter, client_ip


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_per_ip_limit_and_window_reset():
    clock = Clock()
    rl = RateLimiter(per_ip=2, window=60, daily_cap=100, clock=clock)
    rl.check("a"); rl.check("a")
    with pytest.raises(RateLimited) as e:
        rl.check("a")
    assert e.value.retry_after > 0
    rl.check("b")  # other clients unaffected
    clock.t += 61
    rl.check("a")  # window slid


def test_daily_cap_applies_across_clients():
    rl = RateLimiter(per_ip=10, window=60, daily_cap=2, clock=Clock())
    rl.check("a"); rl.check("b")
    with pytest.raises(RateLimited):
        rl.check("c")


def test_cache_is_lru_bounded():
    c = BoundedCache(maxsize=2)
    c.put("a", 1); c.put("b", 2); c.get("a"); c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3


def test_client_ip_prefers_forwarded_for():
    assert client_ip({"x-forwarded-for": "1.2.3.4, 10.0.0.1"}, "9.9.9.9") == "1.2.3.4"
    assert client_ip({}, "9.9.9.9") == "9.9.9.9"


@pytest.fixture
def app_client(monkeypatch):
    import api.main as m

    calls = {"n": 0}

    def fake_text_call(system, user):
        calls["n"] += 1
        return "an answer [c1]"

    monkeypatch.setattr(m, "route", lambda msg: "question")
    monkeypatch.setattr(m, "reranked_search", lambda *a, **k: [{"chunk_id": "c1", "section": "s", "text": "t"}])
    monkeypatch.setattr(m.client, "text_call", fake_text_call, raising=False)
    monkeypatch.setattr(m, "limiter", RateLimiter(per_ip=2, window=3600, daily_cap=100))
    monkeypatch.setattr(m, "reply_cache", BoundedCache())
    m.sessions.clear()
    return TestClient(m.app), calls, m


def test_unknown_ticker_and_bad_message_rejected(app_client):
    c, _, m = app_client
    assert c.post("/chat", json={"ticker": "ZZZZ", "message": "hi"}).status_code == 400
    assert c.post("/chat", json={"ticker": m.TICKERS[0], "message": "x" * 501}).status_code == 400
    assert c.post("/chat", json={"ticker": m.TICKERS[0], "message": "   "}).status_code == 400


def test_repeat_question_is_cached_and_free(app_client):
    c, calls, m = app_client
    body = {"ticker": m.TICKERS[0], "message": "What was revenue?"}
    r1 = c.post("/chat", json=body).json()
    r2 = c.post("/chat", json={**body, "message": "what was  REVENUE?"}).json()
    assert calls["n"] == 1  # second answered from cache
    assert r1["text"] == r2["text"] and r1["session_id"] != r2["session_id"]


def test_rate_limit_returns_429_but_cached_replies_still_served(app_client):
    c, calls, m = app_client
    t = m.TICKERS[0]
    assert c.post("/chat", json={"ticker": t, "message": "q1"}).status_code == 200
    assert c.post("/chat", json={"ticker": t, "message": "q2"}).status_code == 200
    r = c.post("/chat", json={"ticker": t, "message": "q3"})
    assert r.status_code == 429 and "Retry-After" in r.headers
    assert c.post("/chat", json={"ticker": t, "message": "q1"}).status_code == 200


def test_sessions_are_bounded(app_client, monkeypatch):
    c, _, m = app_client
    monkeypatch.setattr(m, "MAX_SESSIONS", 2)
    monkeypatch.setattr(m, "limiter", RateLimiter(per_ip=100, window=3600, daily_cap=100))
    for i in range(4):
        c.post("/chat", json={"ticker": m.TICKERS[0], "message": f"q{i}", "session_id": f"s{i}"})
    assert len(m.sessions) == 2
