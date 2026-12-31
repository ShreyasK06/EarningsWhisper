# Retrieval (`src/retrieval/`)

## What it does
Four retrievers behind one shape, `search(query, k, ticker=None, fiscal_quarter=None)`, so eval, generation and the API share the same code (README).

| File | Retriever |
|---|---|
| `dense.py` | `dense_search` over the Qdrant `earnings_chunks` collection. |
| `bm25.py` | `bm25_search` over `data/processed/chunks.jsonl`, for exact numbers and entity names. |
| `hybrid.py` | `hybrid_search`: dense + BM25 fused with Reciprocal Rank Fusion. |
| `rerank.py` | `reranked_search`: cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` on top of hybrid. **Default** for generation and Q&A. |

## Results (per README, 47 golden questions, 2,079 chunks)
Recall@5: dense 0.447, hybrid 0.617, reranked 0.638. Hybrid edges reranked only at k=10.

## Gotchas
- Filter by both `ticker` and `fiscal_quarter` for per-filing signals; ticker alone blends quarters (README design decisions).
- The default flipped from dense to reranked only after the golden set grew from 20 to 47 questions (README "How the default retriever changed").
- The API warms up `reranked_search` at startup because a cold model load took about 70s (`api/main.py` `lifespan`).
- `api/main.py`'s module docstring still says "dense retrieval"; the code uses `reranked_search`.
- Tests: `tests/retrieval/`.
