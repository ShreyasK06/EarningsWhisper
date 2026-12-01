# Multi-agent debate vs single-LLM: head-to-head

rounds=2, judge_n=10, filings=75

## Signals and backtest

| pipeline | signals | directional | hit rate | mean return | faithfulness (n judged) | skipped | s/filing | LLM calls/filing |
|---|---|---|---|---|---|---|---|---|
| single | 75 | 41 | 48.8% | -0.8% | 0.98 (11) | 0 | 10.8 | n/a |
| debate | 75 | 36 | 52.8% | -0.9% | 0.87 (10) | 0 | 66.6 | n/a |

## Skeptic stats (debate)

| pipeline | bull claims verified | bear claims verified | claims dropped/filing |
|---|---|---|---|
| debate | 85.6% | 87.4% | 2.6 |

## Paired comparison (filings both pipelines produced)

- shared filings: 75
- signal agreement rate: 70.7%
- both directional and scored: 28
- only single correct: 0; only debate correct: 1
- exact two-sided sign (McNemar) test p = 1.000
- n is small; a p-value here is illustrative, not conclusive.

## Retrieval (golden set)

| retriever | recall@1 | recall@3 | recall@5 | mrr |
|---|---|---|---|---|
| baseline reranked | 0.404 | 0.489 | 0.638 | 0.477 |
| RetrieverAgent | 0.319 | 0.447 | 0.596 | 0.408 |

n cases = 47

## How to read this

- Small n. Directional signal counts are in the tens, so a hit-rate gap of several points is well within noise; the sign test above will rarely reach significance.
- Null baseline: the single pipeline's README backtest hit rate is 48.44% (75 signals, 64 directional), indistinguishable from a coin flip. Neither pipeline should be called predictive unless it clearly beats chance on a larger sample.
- Faithfulness is an LLM judge over a small fixed subsample (same filings for both pipelines); it measures grounding in retrieved text, not correctness of the call.
- Cost and latency: debate runs several LLM calls per filing versus one for single. Seconds per filing is wall-clock; LLM call counts appear only when the harness supplied a counter.
- Skipped filings are excluded from each pipeline's stats; the paired section uses only filings both succeeded on.
