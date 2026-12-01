"""Head-to-head evaluation: single-LLM pipeline vs multi-agent debate.

Everything that touches an LLM, the vector index, or yfinance is injected
(generate_fn / judge_fn / score_fn / search_fn) so the logic here is pure
and testable with fakes.

generate_fn(ticker, fiscal_quarter) -> (signal, chunks) or (signal, chunks, trace)
judge_fn(reasoning, chunks)         -> (score, claims)       [faithfulness.judge]
score_fn(signals)                   -> DataFrame with hit/return [score_signals.score]
search_fn(question, k)              -> list of hits with "chunk_id"
"""
import time
from math import comb
from pathlib import Path
from statistics import mean

from src.eval.metrics import recall_at_k, reciprocal_rank

NULL_BASELINE_HIT_RATE = 0.4844  # README: 75 signals, 64 directional, single pipeline


def filing_key(rec: dict) -> tuple:
    return (rec["ticker"], rec["fiscal_quarter"], rec.get("filed_datetime"))


def judge_indices(n_filings: int, judge_n: int) -> list[int]:
    """Fixed, evenly spaced sample of filing indices (same for every pipeline)."""
    if judge_n <= 0 or n_filings <= 0:
        return []
    if judge_n >= n_filings:
        return list(range(n_filings))
    return [i * n_filings // judge_n for i in range(judge_n)]


def trace_stats(trace) -> dict:
    """Skeptic stats from a DebateTrace (or None)."""
    if trace is None:
        return {}
    report = trace.skeptic
    audits = report.audits
    dropped = sum(1 for a in audits if not a.verified)
    return {
        "bull_verified_rate": report.rate("bull"),
        "bear_verified_rate": report.rate("bear"),
        "claims_dropped": dropped,
        "claims_audited": len(audits),
    }


def run_pipeline(name, generate_fn, filings, judge_n=10, judge_fn=None,
                 cached=None, on_record=None, llm_calls_fn=None, log=None) -> dict:
    """Run one pipeline over filings.

    cached: {filing_key: record} from a previous run; reused unless the filing
    is in the judge sample and was never judged (chunks are needed to judge).
    on_record: callback(record) after each fresh record (for incremental caching).
    llm_calls_fn: optional zero-arg callable returning a cumulative LLM call count.
    """
    cached = cached or {}
    sample = set(judge_indices(len(filings), judge_n)) if judge_fn else set()
    records, skipped = [], []
    for idx, f in enumerate(filings):
        key = filing_key(f)
        want_judge = idx in sample
        prev = cached.get(key)
        if prev is not None and (not want_judge or prev.get("judged")):
            records.append(prev)
            continue
        t0 = time.perf_counter()
        calls0 = llm_calls_fn() if llm_calls_fn else None
        try:
            out = generate_fn(f["ticker"], f["fiscal_quarter"])
            signal, chunks = out[0], out[1]
            trace = out[2] if len(out) > 2 else None
        except Exception as e:  # per-filing isolation, like scripts/backtest.py
            if log:
                log(f"  SKIP {f['ticker']} {f['fiscal_quarter']}: {type(e).__name__}: {e}")
            skipped.append({"ticker": f["ticker"], "fiscal_quarter": f["fiscal_quarter"],
                            "error": f"{type(e).__name__}: {e}"})
            continue
        seconds = time.perf_counter() - t0
        rec = {
            "ticker": f["ticker"],
            "fiscal_quarter": f["fiscal_quarter"],
            "filed_datetime": f.get("filed_datetime"),
            "signal": signal.signal,
            "confidence": signal.confidence,
            "seconds": seconds,
            "llm_calls": (llm_calls_fn() - calls0) if llm_calls_fn else None,
            "judged": False,
            "faithfulness": None,
        }
        rec.update(trace_stats(trace))
        if want_judge:
            try:
                score, _claims = judge_fn(signal.reasoning, chunks)
                rec["faithfulness"] = score
                rec["judged"] = True
            except Exception as e:
                if log:
                    log(f"  judge failed {f['ticker']} {f['fiscal_quarter']}: {e}")
        records.append(rec)
        if on_record:
            on_record(rec)
    return {"name": name, "records": records, "skipped": skipped}


def sign_test_p(b: int, c: int) -> float:
    """Two-sided exact sign (McNemar exact) test on discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _scored(records, score_fn) -> dict:
    """filing_key -> {"hit": bool|None, "return": float} for filings with prices."""
    if not records:
        return {}
    df = score_fn([{k: r[k] for k in ("ticker", "fiscal_quarter", "filed_datetime", "signal", "confidence")}
                   for r in records])
    out = {}
    for row in df.to_dict("records") if len(df) else []:
        hit = row.get("hit")
        hit = None if hit is None or hit != hit else bool(hit)
        out[filing_key(row)] = {"hit": hit, "return": row["return"]}
    return out


def summarize(runs: dict, score_fn) -> dict:
    """runs: {name: run_pipeline(...) output}. Returns per-pipeline stats and,
    if exactly two pipelines, a paired comparison on shared filings."""
    per = {}
    scored = {}
    for name, run in runs.items():
        recs = run["records"]
        sc = _scored(recs, score_fn)
        scored[name] = sc
        hits = [v["hit"] for v in sc.values() if v["hit"] is not None]
        rets = [v["return"] for v in sc.values() if v["hit"] is not None]
        faith = [r["faithfulness"] for r in recs if r.get("faithfulness") is not None]
        secs = [r["seconds"] for r in recs if r.get("seconds") is not None]
        calls = [r["llm_calls"] for r in recs if r.get("llm_calls") is not None]
        stat = {
            "n_signals": len(recs),
            "n_scored": len(sc),
            "n_directional": len(hits),
            "hit_rate": mean(hits) if hits else None,
            "mean_return": mean(rets) if rets else None,
            "mean_faithfulness": mean(faith) if faith else None,
            "n_judged": len(faith),
            "skipped": len(run["skipped"]),
            "mean_seconds": mean(secs) if secs else None,
            "mean_llm_calls": mean(calls) if calls else None,
        }
        for field in ("bull_verified_rate", "bear_verified_rate", "claims_dropped"):
            vals = [r[field] for r in recs if r.get(field) is not None]
            stat[f"mean_{field}"] = mean(vals) if vals else None
        per[name] = stat

    result = {"pipelines": per, "paired": None}
    names = list(runs)
    if len(names) == 2:
        a, b = names
        ra = {filing_key(r): r for r in runs[a]["records"]}
        rb = {filing_key(r): r for r in runs[b]["records"]}
        shared = sorted(set(ra) & set(rb), key=str)
        agree = sum(ra[k]["signal"] == rb[k]["signal"] for k in shared)
        only_a = only_b = both_dir = 0
        for k in shared:
            ha = scored[a].get(k, {}).get("hit")
            hb = scored[b].get(k, {}).get("hit")
            if ha is None or hb is None:
                continue
            both_dir += 1
            if ha and not hb:
                only_a += 1
            elif hb and not ha:
                only_b += 1
        result["paired"] = {
            "a": a, "b": b,
            "n_shared": len(shared),
            "agreement_rate": agree / len(shared) if shared else None,
            "n_both_directional": both_dir,
            f"only_{a}_correct": only_a,
            f"only_{b}_correct": only_b,
            "p_value": sign_test_p(only_a, only_b),
            "note": "n is small; a p-value here is illustrative, not conclusive.",
        }
    return result


def compare_retrieval(single_search_fn, agent_search_fn, cases, ks=(1, 3, 5)) -> dict:
    """Pure Recall@k / MRR for two search fns on golden cases. Searches once at
    max(ks) and truncates, so no metrics DB is touched."""
    kmax = max(ks)
    out = {}
    for name, fn in (("single", single_search_fn), ("agent", agent_search_fn)):
        recalls = {k: [] for k in ks}
        rrs = []
        for case in cases:
            ids = [h["chunk_id"] for h in fn(case["question"], k=kmax)]
            rel = case["relevant_chunk_ids"]
            for k in ks:
                recalls[k].append(recall_at_k(ids, rel, k))
            rrs.append(reciprocal_rank(ids, rel))
        out[name] = {
            **{f"recall@{k}": mean(v) if v else None for k, v in recalls.items()},
            "mrr": mean(rrs) if rrs else None,
            "n_cases": len(cases),
        }
    return out


def _pct(x):
    return "n/a" if x is None else f"{x:.1%}"


def _num(x, fmt="{:.2f}"):
    return "n/a" if x is None else fmt.format(x)


def write_report(results: dict, path) -> Path:
    """results: {"summary": summarize(...), "retrieval": compare_retrieval(...)|None,
    "config": {...}}. Writes markdown and returns the path."""
    summary = results["summary"]
    lines = ["# Multi-agent debate vs single-LLM: head-to-head", ""]
    cfg = results.get("config")
    if cfg:
        lines += [", ".join(f"{k}={v}" for k, v in cfg.items()), ""]

    lines += ["## Signals and backtest", "",
              "| pipeline | signals | directional | hit rate | mean return | faithfulness (n judged) "
              "| skipped | s/filing | LLM calls/filing |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, s in summary["pipelines"].items():
        faith = f"{_num(s['mean_faithfulness'])} ({s['n_judged']})"
        lines.append(
            f"| {name} | {s['n_signals']} | {s['n_directional']} | {_pct(s['hit_rate'])} "
            f"| {_pct(s['mean_return'])} | {faith} | {s['skipped']} "
            f"| {_num(s['mean_seconds'], '{:.1f}')} | {_num(s['mean_llm_calls'], '{:.1f}')} |")
    lines.append("")

    debate_rows = [(n, s) for n, s in summary["pipelines"].items()
                   if s.get("mean_bull_verified_rate") is not None]
    if debate_rows:
        lines += ["## Skeptic stats (debate)", "",
                  "| pipeline | bull claims verified | bear claims verified | claims dropped/filing |",
                  "|---|---|---|---|"]
        for n, s in debate_rows:
            lines.append(f"| {n} | {_pct(s['mean_bull_verified_rate'])} | "
                         f"{_pct(s['mean_bear_verified_rate'])} | "
                         f"{_num(s['mean_claims_dropped'], '{:.1f}')} |")
        lines.append("")

    p = summary.get("paired")
    if p:
        a, b = p["a"], p["b"]
        lines += ["## Paired comparison (filings both pipelines produced)", "",
                  f"- shared filings: {p['n_shared']}",
                  f"- signal agreement rate: {_pct(p['agreement_rate'])}",
                  f"- both directional and scored: {p['n_both_directional']}",
                  f"- only {a} correct: {p[f'only_{a}_correct']}; only {b} correct: {p[f'only_{b}_correct']}",
                  f"- exact two-sided sign (McNemar) test p = {p['p_value']:.3f}",
                  f"- {p['note']}", ""]

    ret = results.get("retrieval")
    if ret:
        keys = [k for k in ret["single"] if k != "n_cases"]
        lines += ["## Retrieval (golden set)", "",
                  "| retriever | " + " | ".join(keys) + " |",
                  "|---|" + "---|" * len(keys)]
        for name, label in (("single", "baseline reranked"), ("agent", "RetrieverAgent")):
            lines.append(f"| {label} | " + " | ".join(_num(ret[name][k], "{:.3f}") for k in keys) + " |")
        lines += ["", f"n cases = {ret['single']['n_cases']}", ""]

    lines += [
        "## How to read this", "",
        f"- Small n. Directional signal counts are in the tens, so a hit-rate gap of several "
        f"points is well within noise; the sign test above will rarely reach significance.",
        f"- Null baseline: the single pipeline's README backtest hit rate is "
        f"{NULL_BASELINE_HIT_RATE:.2%} (75 signals, 64 directional), indistinguishable from a coin flip. "
        f"Neither pipeline should be called predictive unless it clearly beats chance on a larger sample.",
        "- Faithfulness is an LLM judge over a small fixed subsample (same filings for both "
        "pipelines); it measures grounding in retrieved text, not correctness of the call.",
        "- Cost and latency: debate runs several LLM calls per filing versus one for single. "
        "Seconds per filing is wall-clock; LLM call counts appear only when the harness supplied a counter.",
        "- Skipped filings are excluded from each pipeline's stats; the paired section uses only "
        "filings both succeeded on.", ""]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
