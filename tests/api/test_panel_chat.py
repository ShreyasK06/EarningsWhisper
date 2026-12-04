"""Panel mode on /chat: only decision-type asks, precomputed runs are free,
live runs have their own stricter limit, and failures fall back to single."""
import pytest
from fastapi.testclient import TestClient

from api.guards import BoundedCache, RateLimiter
from src.agents.panel_log import build_log, load_panel, save_panel
from src.agents.schemas import ClaimAudit, MarketView, PanelTrace, SkepticReport
from src.generation.schema import Signal
from tests.agents.helpers import arg, claim

SIG = Signal(ticker="AAPL", signal="bullish", confidence=0.6, reasoning="r", supporting_claims=[claim()])


def make_trace(with_market=True):
    market = MarketView(view="bearish", thesis="ran up", confidence=0.5, price_points=["21d +12%"],
                        claims=[claim()]) if with_market else None
    audits = [ClaimAudit(side=s, index=0, chunk_id="c1", chunk_exists=True, span_found=True)
              for s in ("bull", "bear")]
    if with_market:
        audits.append(ClaimAudit(side="market", index=0, chunk_id="c1", chunk_exists=True, span_found=False))
    return PanelTrace(ticker="AAPL", fiscal_quarter="2026Q2", queries=["q1"], chunk_ids=["c1"],
                      bull=arg("bull"), bear=arg("bear"), bull_rebuttal=arg("bull", thesis="bull-reb"),
                      bear_rebuttal=arg("bear", thesis="bear-reb"), skeptic=SkepticReport(audits=audits),
                      signal=SIG, market=market, price_context={"last_close": 1.0})


def test_build_log_marks_verified_and_rejected_quotes():
    log = build_log(make_trace())
    bull = log["agents"][0]
    assert bull["label"] == "Optimist" and bull["rebuttal"]["thesis"] == "bull-reb"
    assert bull["rebuttal"]["claims"][0]["verified"] is True
    assert bull["opening"]["claims"][0]["verified"] is None  # only the final argument was audited
    assert log["market"]["claims"][0]["verified"] is False  # the span was not found
    assert log["skeptic"] == {"total": 3, "verified": 2}
    assert log["supervisor"]["signal"] == "bullish"


def test_build_log_without_market_expert():
    assert build_log(make_trace(with_market=False))["market"] is None


def test_panel_store_round_trip(tmp_path):
    p = tmp_path / "panels.json"
    assert load_panel("AAPL", "2026Q2", path=p) is None
    save_panel("AAPL", "2026Q2", {"a": 1}, {"b": 2}, path=p)
    save_panel("MSFT", "2026Q1", {"a": 3}, {"b": 4}, path=p)
    assert load_panel("AAPL", "2026Q2", path=p) == {"signal": {"a": 1}, "log": {"b": 2}}


@pytest.fixture
def panel_client(monkeypatch):
    import api.main as m

    state = {"live": 0, "single": 0, "fail": False, "pre": None}

    def fake_run_panel(ticker, quarter):
        state["live"] += 1
        if state["fail"]:
            raise RuntimeError("no verified evidence")
        return SIG, [], make_trace()

    def fake_single(ticker, fiscal_quarter=None):
        state["single"] += 1
        return SIG, []

    monkeypatch.setattr(m, "route", lambda msg: "mixed" if "hearing" in msg else ("directional" if "buy" in msg else "question"))
    monkeypatch.setattr(m, "latest_fiscal_quarter", lambda t: "2026Q2")
    monkeypatch.setattr(m, "run_panel", fake_run_panel)
    monkeypatch.setattr(m, "generate_signal", fake_single)
    monkeypatch.setattr(m, "load_panel", lambda t, q: state["pre"])
    monkeypatch.setattr(m, "reranked_search", lambda *a, **k: [{"chunk_id": "c1", "section": "s", "text": "t"}])
    monkeypatch.setattr(m.client, "text_call", lambda s, u: "ans", raising=False)
    monkeypatch.setattr(m, "limiter", RateLimiter(per_ip=100, window=3600, daily_cap=100))
    monkeypatch.setattr(m, "panel_limiter", RateLimiter(per_ip=1, window=3600, daily_cap=100))
    monkeypatch.setattr(m, "reply_cache", BoundedCache())
    m.sessions.clear()
    return TestClient(m.app), state, m


def post(c, m, message, mode="multi"):
    return c.post("/chat", json={"ticker": m.TICKERS[0], "message": message, "mode": mode})


def test_single_mode_never_runs_the_panel(panel_client):
    c, st, m = panel_client
    r = post(c, m, "should I buy?", mode="single").json()
    assert "panel" not in r and st["live"] == 0 and st["single"] == 1


def test_multi_mode_normal_questions_stay_single_agent(panel_client):
    c, st, m = panel_client
    r = post(c, m, "what was revenue?").json()
    assert r["type"] == "answer" and st["live"] == 0 and st["single"] == 0


def test_multi_mode_decision_runs_live_panel_and_includes_log(panel_client):
    c, st, m = panel_client
    r = post(c, m, "should I buy?").json()
    assert r["type"] == "signal" and r["panel_source"] == "live" and r["panel"]["agents"][0]["id"] == "bull"
    assert st["live"] == 1 and st["single"] == 0 and r["session_id"]


def test_precomputed_panel_is_free_and_skips_the_panel_limit(panel_client):
    c, st, m = panel_client
    st["pre"] = {"signal": SIG.model_dump(), "log": {"ticker": "AAPL"}}
    for q in ("should I buy?", "buy now or wait?", "buy more?"):
        r = post(c, m, q)
        assert r.status_code == 200 and r.json()["panel_source"] == "precomputed"
    assert st["live"] == 0


def test_live_panel_has_its_own_stricter_limit(panel_client):
    c, st, m = panel_client
    assert post(c, m, "should I buy?").status_code == 200
    r = post(c, m, "buy or sell?")
    assert r.status_code == 429 and "Retry-After" in r.headers
    assert post(c, m, "what was revenue?").status_code == 200  # normal questions are unaffected


def test_panel_failure_falls_back_to_the_single_agent(panel_client):
    c, st, m = panel_client
    st["fail"] = True
    r = post(c, m, "should I buy?").json()
    assert r["type"] == "signal" and "panel" not in r and st["single"] == 1


def test_panel_and_single_replies_are_cached_separately(panel_client):
    c, st, m = panel_client
    post(c, m, "should I buy?", mode="single")
    r = post(c, m, "should I buy?", mode="multi").json()
    assert r["panel_source"] == "live"
    post(c, m, "should I buy?", mode="multi")
    assert st["live"] == 1  # the repeat panel ask came from cache


def test_mixed_ask_in_panel_mode_runs_the_agents_and_answers_the_specific_question(panel_client):
    c, st, m = panel_client
    r = post(c, m, "what happens to the stock after the recent hearings?").json()
    assert r["type"] == "signal" and r["panel_source"] == "live" and r["panel"]["agents"]
    assert r["direct_answer"]["text"] == "ans" and r["direct_answer"]["citations"][0]["chunk_id"] == "c1"
    assert st["live"] == 1 and st["single"] == 0


def test_mixed_ask_in_single_mode_is_just_a_direct_answer(panel_client):
    c, st, m = panel_client
    r = post(c, m, "what happens to the stock after the recent hearings?", mode="single").json()
    assert r["type"] == "answer" and "panel" not in r and st["live"] == 0 and st["single"] == 0


def test_mixed_ask_falls_back_to_a_direct_answer_when_the_panel_fails(panel_client):
    c, st, m = panel_client
    st["fail"] = True
    r = post(c, m, "what happens to the stock after the recent hearings?").json()
    assert r["type"] == "answer" and "panel" not in r
