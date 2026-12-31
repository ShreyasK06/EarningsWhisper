# Ingestion (`src/ingestion/`)

## What it does
Downloads Item 2.02 ("Results of Operations") 8-Ks from SEC EDGAR, extracts the EX-99.1 press release, splits it into section-aware chunks and embeds them into a local Qdrant collection.

## Key files
| File | Role |
|---|---|
| `fetch.py` | `fetch_all` via `sec-edgar-downloader`; over-fetches and filters out unrelated 8-Ks. Needs `SEC_EDGAR_COMPANY_NAME` / `SEC_EDGAR_EMAIL` for EDGAR's User-Agent. |
| `parse.py` | `is_earnings_8k`, `extract_ex99_1`, `html_to_clean_text`, `parse_filing_dates` (captures SEC `ACCEPTANCE-DATETIME`). Reads `data/raw/sec-edgar-filings/...`, writes `data/processed/{TICKER}_{accession}.json`. |
| `chunk.py` | Regex `HEADER_PATTERNS` split sections; narrative sentence-packed with nltk, tables line-packed; a chunk never crosses a section. Default bucket `PreparedRemarks`. `calendar_quarter` maps dates to fiscal quarter labels. Output `data/processed/chunks.jsonl`. |
| `embed.py` | `BAAI/bge-small-en-v1.5`; queries get the BGE instruction prefix, documents don't. Upserts to Qdrant local mode at `QDRANT_PATH` (default `./qdrant_data`), collection `earnings_chunks`. |
| `scripts/ingest_all.py` | End-to-end CLI: `--tickers ... --quarters N`. |

## Gotchas (per README)
- TSLA (letter-spaced PDF text) and UNH (mid-paragraph headers) land mostly in `PreparedRemarks`; the fix belongs in `parse.py`.
- JPM has 2 and XOM has 1 filing in the fetch window; that is EDGAR availability, not a bug.
- `qdrant_data/` is committed on purpose so the backend ships a pre-built index; only `qdrant_data/.lock` is ignored (`.gitignore`).
- Set `QDRANT_HOST` / `QDRANT_PORT` only to use a real Qdrant server (`config.py`).
- Tests: `tests/ingestion/test_embed_caching.py`.
