# scripts/compare_pipelines.py
"""CLI: head-to-head, single-LLM pipeline vs multi-agent debate.

Generates signals for every ingested filing with both pipelines (cached to
data/processed/compare/{single,debate}.jsonl; reruns skip cached filings),
backtests them, judges faithfulness on a fixed subsample, compares retrieval
on the golden set, and writes a markdown report.

Requires LLM API keys in .env and internet access for yfinance.

Usage:
    python scripts/compare_pipelines.py [--rounds 2] [--judge-n 10] [--limit N]
                                        [--skip-retrieval] [--out docs/multi_agent_comparison.md]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.eval.compare import (compare_retrieval, filing_key, run_pipeline,
                              summarize, write_report)

CACHE_DIR = config.PROCESSED_DIR / "compare"


def load_cache(path: Path) -> dict:
    cache = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[filing_key(rec)] = rec
    return cache


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=2, help="debate rounds (1=opening only, 2=+rebuttal)")
    ap.add_argument("--judge-n", type=int, default=10, help="filings to run the faithfulness judge on")
    ap.add_argument("--limit", type=int, default=None, help="cap number of filings (smoke runs)")
    ap.add_argument("--skip-retrieval", action="store_true", help="skip the golden-set retrieval comparison")
    ap.add_argument("--out", default="docs/multi_agent_comparison.md")
    args = ap.parse_args()

    # Lazy imports: heavy / network-bound deps only when actually running.
    from scripts.backtest import list_filings
    from src.agents.orchestrator import run_debate
    from src.backtest.score_signals import score
    from src.eval.faithfulness import judge
    from src.generation.generate import generate_signal

    filings = list_filings()
    if args.limit:
        filings = filings[: args.limit]
    print(f"{len(filings)} filings")

    def single_fn(ticker, quarter):
        return generate_signal(ticker, fiscal_quarter=quarter)

    def debate_fn(ticker, quarter):
        return run_debate(ticker, fiscal_quarter=quarter, rounds=args.rounds)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    runs = {}
    for name, fn in (("single", single_fn), ("debate", debate_fn)):
        path = CACHE_DIR / f"{name}.jsonl"
        cached = load_cache(path)
        print(f"\n=== {name} ({len(cached)} cached) ===")
        with path.open("a", encoding="utf-8") as f:
            def on_record(rec, f=f):
                f.write(json.dumps(rec) + "\n")
                f.flush()
            runs[name] = run_pipeline(name, fn, filings, judge_n=args.judge_n, judge_fn=judge,
                                      cached=cached, on_record=on_record, log=print)

    summary = summarize(runs, score)

    retrieval = None
    if not args.skip_retrieval:
        from src.agents.retriever import RetrieverAgent
        from src.eval.run_eval import load_eval_set
        from src.retrieval.rerank import reranked_search
        agent = RetrieverAgent()
        retrieval = compare_retrieval(reranked_search, agent.search, load_eval_set())

    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    write_report({"summary": summary, "retrieval": retrieval,
                  "config": {"rounds": args.rounds, "judge_n": args.judge_n, "filings": len(filings)}}, out)
    print(f"\nreport -> {out}")


if __name__ == "__main__":
    main()
