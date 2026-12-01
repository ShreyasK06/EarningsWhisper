from src.agents import retriever as rt


def hit(cid):
    return {"chunk_id": cid, "text": cid, "section": "s"}


class Client:
    def __init__(self, resp):
        self.resp = resp

    def structured_call(self, *a):
        if isinstance(self.resp, Exception):
            raise self.resp
        return self.resp


def test_queries_degrade_when_llm_raises(monkeypatch):
    monkeypatch.setattr(rt, "get_client", lambda b=None: Client(RuntimeError("x")))
    assert rt.RetrieverAgent().queries_for_ticker("AAPL") == list(rt.CONTEXT_QUERIES)


def test_queries_expanded(monkeypatch):
    monkeypatch.setattr(rt, "get_client", lambda b=None: Client({"queries": [" a ", "", "b", "c", "d"]}))
    q = rt.RetrieverAgent(extra_queries=3).queries_for_ticker("AAPL")
    assert q == list(rt.CONTEXT_QUERIES) + ["a", "b", "c"]


def test_queries_use_llm_false(monkeypatch):
    monkeypatch.setattr(rt, "get_client", lambda b=None: (_ for _ in ()).throw(AssertionError))
    assert rt.RetrieverAgent(use_llm=False).queries_for_ticker("AAPL") == list(rt.CONTEXT_QUERIES)


def test_gather_dedups_and_passes_filters(monkeypatch):
    calls = []

    def fake(q, k, ticker=None, fiscal_quarter=None, **kw):
        calls.append((q, k, ticker, fiscal_quarter))
        return [hit("shared"), hit(f"own-{q}")]

    monkeypatch.setattr(rt, "reranked_search", fake)
    chunks, queries = rt.RetrieverAgent(use_llm=False).gather("AAPL", "Q1-2025", k_each=2)
    ids = [c["chunk_id"] for c in chunks]
    assert ids.count("shared") == 1 and len(ids) == 1 + len(queries)
    assert all(c[1:] == (2, "AAPL", "Q1-2025") for c in calls)


def test_search_rrf_fuses_and_returns_top_k(monkeypatch):
    rankings = {"q": [hit("a"), hit("b"), hit("c")], "p1": [hit("b"), hit("a")], "p2": [hit("b"), hit("d")]}
    seen = []

    def fake(q, k, ticker=None, fiscal_quarter=None, pool=None):
        seen.append((ticker, fiscal_quarter))
        return rankings[q]

    monkeypatch.setattr(rt, "reranked_search", fake)
    monkeypatch.setattr(rt, "get_client", lambda b=None: Client({"queries": ["p1", "p2"]}))
    out = rt.RetrieverAgent(extra_queries=2).search("q", k=2, ticker="AAPL", fiscal_quarter="Q1")
    assert [h["chunk_id"] for h in out] == ["b", "a"]
    assert seen == [("AAPL", "Q1")] * 3


def test_search_without_llm_is_plain(monkeypatch):
    monkeypatch.setattr(rt, "reranked_search", lambda q, **k: [hit("a"), hit("b")])
    out = rt.RetrieverAgent(use_llm=False).search("q", k=1)
    assert [h["chunk_id"] for h in out] == ["a"]


def test_rrf_weights_favor_original_query():
    a = [{"chunk_id": "A"}, {"chunk_id": "B"}]
    b = [{"chunk_id": "B"}, {"chunk_id": "A"}]
    assert [h["chunk_id"] for h in rt._rrf([a, b])][0] in {"A", "B"}  # tie without weights
    assert [h["chunk_id"] for h in rt._rrf([a, b], weights=[2.0, 1.0])][0] == "A"
    assert [h["chunk_id"] for h in rt._rrf([a, b], weights=[1.0, 2.0])][0] == "B"
