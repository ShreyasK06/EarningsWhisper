"""Retriever agent: widens retrieval beyond the four fixed context queries.

An LLM proposes ticker-specific queries (and paraphrases of a question for
Q&A). Each query goes through the existing reranked search and the ranked
lists are fused with reciprocal rank fusion. If the LLM call fails, it
degrades to the fixed queries, so the debate never depends on query expansion.
"""
from pydantic import BaseModel

from src.generation.generate import CONTEXT_QUERIES
from src.generation.llm_client import get_client
from src.retrieval.rerank import reranked_search

RRF_K = 60

EXPAND_SYSTEM = (
    "You write search queries for retrieving passages from a company's earnings "
    "press release. Return short, distinct queries covering different angles. "
    "Do not repeat the queries already given."
)


class Queries(BaseModel):
    queries: list[str]


def _expand(prompt: str, n: int, backend: str | None) -> list[str]:
    try:
        raw = get_client(backend).structured_call(EXPAND_SYSTEM, prompt, Queries.model_json_schema())
        return [q.strip() for q in Queries(**raw).queries if q.strip()][:n]
    except Exception:
        return []


ORIGINAL_QUERY_WEIGHT = 2.0  # the user's own wording outranks LLM paraphrases


def _rrf(rankings: list[list[dict]], weights: list[float] | None = None) -> list[dict]:
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for ranking, w in zip(rankings, weights):
        for rank, hit in enumerate(ranking):
            cid = hit["chunk_id"]
            by_id.setdefault(cid, hit)
            scores[cid] = scores.get(cid, 0.0) + w / (RRF_K + rank + 1)
    return [by_id[cid] for cid in sorted(scores, key=lambda c: -scores[c])]


class RetrieverAgent:
    def __init__(self, backend: str | None = None, extra_queries: int = 3, use_llm: bool = True):
        self.backend = backend
        self.extra_queries = extra_queries
        self.use_llm = use_llm

    def queries_for_ticker(self, ticker: str) -> list[str]:
        queries = list(CONTEXT_QUERIES)
        if self.use_llm and self.extra_queries:
            prompt = (
                f"Company: {ticker}. Already-used queries: {CONTEXT_QUERIES}. "
                f"Write {self.extra_queries} more queries that would surface evidence a bull or a "
                "bear would want: one-time items, guidance changes, segment or geographic detail, "
                "management hedging."
            )
            queries += _expand(prompt, self.extra_queries, self.backend)
        return queries

    def gather(self, ticker: str, fiscal_quarter: str | None = None, k_each: int = 3):
        """Returns (chunks, queries). Chunks are deduped across queries."""
        queries = self.queries_for_ticker(ticker)
        seen: set[str] = set()
        chunks: list[dict] = []
        for q in queries:
            for hit in reranked_search(q, k=k_each, ticker=ticker, fiscal_quarter=fiscal_quarter):
                if hit["chunk_id"] not in seen:
                    seen.add(hit["chunk_id"])
                    chunks.append(hit)
        return chunks, queries

    def search(self, question: str, k: int = 5, ticker: str | None = None,
               fiscal_quarter: str | None = None, pool: int = 20) -> list[dict]:
        """Drop-in `search_fn` for the golden-set evaluator: the question plus
        LLM paraphrases, each reranked, fused with RRF."""
        queries = [question]
        if self.use_llm and self.extra_queries:
            prompt = (
                f"Question: {question}\nWrite {self.extra_queries} differently worded queries "
                "that would retrieve the passage answering it."
            )
            queries += _expand(prompt, self.extra_queries, self.backend)
        rankings = [
            reranked_search(q, k=pool, ticker=ticker, fiscal_quarter=fiscal_quarter, pool=pool)
            for q in queries
        ]
        weights = [ORIGINAL_QUERY_WEIGHT] + [1.0] * (len(queries) - 1)
        return _rrf(rankings, weights)[:k]
