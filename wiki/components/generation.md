# Generation (`src/generation/`)

## What it does
Turns retrieved excerpts into a structured, cited `Signal`, through a provider-agnostic LLM client with retry rules and a spend cap.

## Key files
| File | Role |
|---|---|
| `schema.py` | `Signal` (ticker, signal in bullish/bearish/neutral, confidence 0..1, reasoning, `supporting_claims` with `min_length=1`) and `SupportingClaim`. |
| `generate.py` | `gather_context` runs fixed `CONTEXT_QUERIES` through `reranked_search` (ticker + fiscal quarter); `generate_signal` calls the LLM with the schema. |
| `prompts.py` | `build_user_prompt`. |
| `llm_client.py` | `LLMClient`, `GeminiClient`, `ClaudeClient`, `get_client`; `flatten_schema` resolves `$ref`/`$defs` for Gemini; retries 503s, timeouts and 429s that carry a `retryDelay`, fails fast on a 429 without one. |
| `budget.py` | `BudgetGuard`: checks every Claude call against a running total in `data/budget.json` (gitignored); raises `BudgetExceeded` at `ANTHROPIC_BUDGET_USD` (default 4.0). |

## Config (`config.py`)
`LLM_BACKEND` (default `gemini`), `GEMINI_MODEL` (default `gemini-3.1-flash-lite`), `CLAUDE_MODEL` (default `claude-haiku-5-5`), `CLAUDE_EFFORT` (default `low`), per-agent `AGENT_<NAME>_BACKEND`.

## Gotchas
- README sections disagree on the backend: "LLM backend" describes a Claude-to-Gemini migration, while the multi-agent comparison and both deploy scripts use Claude (`scripts/deploy_cloud_run.sh` sets `LLM_BACKEND=claude`, `CLAUDE_MODEL=claude-haiku-5-5`). Both backends are live in code.
- An uncited signal is a validation error, retried once with the error shown to the model (README).
- The in-process budget resets on every cold start; the provider console limit is the real backstop (`scripts/deploy_cloud_run.sh` comment).
- Tests: `tests/generation/`.
