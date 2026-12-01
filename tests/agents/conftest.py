"""Stub the heavy retrieval stack (rank_bm25, qdrant, sentence-transformers) so
agent modules import without it. Tests monkeypatch `reranked_search` per module."""
import sys
import types

if "src.retrieval.rerank" not in sys.modules:
    try:
        import src.retrieval.rerank  # noqa: F401
    except Exception:
        stub = types.ModuleType("src.retrieval.rerank")
        stub.reranked_search = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("reranked_search must be monkeypatched in tests"))
        sys.modules["src.retrieval.rerank"] = stub
        import src.retrieval
        src.retrieval.rerank = stub
