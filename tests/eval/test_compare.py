from types import SimpleNamespace

import pandas as pd
import pytest

from src.eval.compare import (compare_retrieval, judge_indices, run_pipeline,
                              sign_test_p, summarize, write_report)


def filings(n):
    return [{"ticker": f"T{i}", "fiscal_quarter": "2025Q1", "filed_datetime": f"2025-01-{i+1:02d}T20:00:00"}
            for i in range(n)]


def sig(direction="bullish", conf=0.8):
    return SimpleNamespace(signal=direction, confidence=conf, reasoning="because")


def make_gen(mapping, fail=()):
    def gen(ticker, quarter):
        if ticker in fail:
            raise RuntimeError("boom")
        return sig(mapping.get(ticker, "bullish")), [{"chunk_id": "c", "text": "x"}]
    return gen


def fake_score(returns):
    """returns: {ticker: forward return}; missing ticker = no price data."""
    def score(signals):
        rows = []
        for s in signals:
            if s["ticker"] not in returns:
                continue
            r = returns[s["ticker"]]
            hit = None if s["signal"] == "neutral" else bool((s["signal"] == "bullish") == (r > 0))
            rows.append({**s, "return": r, "hit": hit})
        return pd.DataFrame(rows)
    return score


def test_judge_indices_deterministic_and_even():
    assert judge_indices(10, 5) == [0, 2, 4, 6, 8]
    assert judge_indices(10, 5) == judge_indices(10, 5)
    assert judge_indices(3, 10) == [0, 1, 2]
    assert judge_indices(10, 0) == []


def test_run_pipeline_skips_and_judges_same_sample():
    judged = []

    def judge(reasoning, chunks):
        judged.append(reasoning)
        return 0.5, []

    run = run_pipeline("single", make_gen({}, fail={"T1"}), filings(4), judge_n=2, judge_fn=judge)
    assert len(run["records"]) == 3
    assert [s["ticker"] for s in run["skipped"]] == ["T1"]
    # sample = indices 0 and 2
    scored = {r["ticker"]: r["faithfulness"] for r in run["records"]}
    assert scored == {"T0": 0.5, "T2": 0.5, "T3": None}


def test_run_pipeline_trace_stats_and_cache():
    audits = [SimpleNamespace(verified=True), SimpleNamespace(verified=False)]
    trace = SimpleNamespace(skeptic=SimpleNamespace(
        audits=audits, rate=lambda side: 0.5 if side == "bull" else 1.0))
    calls = []

    def gen(t, q):
        calls.append(t)
        return sig(), [], trace

    run1 = run_pipeline("debate", gen, filings(2), judge_n=0)
    r = run1["records"][0]
    assert r["bull_verified_rate"] == 0.5 and r["bear_verified_rate"] == 1.0 and r["claims_dropped"] == 1
    cached = {(x["ticker"], x["fiscal_quarter"], x["filed_datetime"]): x for x in run1["records"]}
    run_pipeline("debate", gen, filings(2), judge_n=0, cached=cached)
    assert len(calls) == 2  # second run fully served from cache


def test_summarize_and_mcnemar():
    fl = filings(8)
    # single: bullish everywhere; debate: bearish on T0..T5 (so wins where return<0)
    rets = {f"T{i}": (-0.01 if i < 6 else 0.02) for i in range(8)}
    single = run_pipeline("single", make_gen({}), fl, judge_n=0)
    debate = run_pipeline("debate", make_gen({f"T{i}": "bearish" for i in range(6)}), fl, judge_n=0)
    s = summarize({"single": single, "debate": debate}, fake_score(rets))
    assert s["pipelines"]["single"]["hit_rate"] == 2 / 8
    assert s["pipelines"]["debate"]["hit_rate"] == 1.0
    assert s["pipelines"]["single"]["mean_return"] == pytest.approx((-0.06 + 0.04) / 8)
    p = s["paired"]
    assert p["agreement_rate"] == 2 / 8
    assert p["only_debate_correct"] == 6 and p["only_single_correct"] == 0
    # exact two-sided: 2 * C(6,0)/2^6 = 1/32
    assert p["p_value"] == pytest.approx(1 / 32)


def test_sign_test_values():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(3, 3) == 1.0
    assert sign_test_p(1, 4) == pytest.approx(2 * (1 + 5) / 32)


def test_summarize_neutral_and_skipped_excluded():
    fl = filings(3)
    single = run_pipeline("single", make_gen({"T0": "neutral"}, fail={"T2"}), fl, judge_n=0)
    debate = run_pipeline("debate", make_gen({}), fl, judge_n=0)
    s = summarize({"single": single, "debate": debate}, fake_score({"T0": 0.1, "T1": 0.1, "T2": 0.1}))
    assert s["pipelines"]["single"]["n_directional"] == 1
    assert s["pipelines"]["single"]["skipped"] == 1
    assert s["paired"]["n_shared"] == 2
    assert s["paired"]["n_both_directional"] == 1


def test_compare_retrieval():
    cases = [{"question": "q1", "relevant_chunk_ids": ["a"]},
             {"question": "q2", "relevant_chunk_ids": ["b"]}]
    single = lambda q, k: [{"chunk_id": "x"}, {"chunk_id": "a" if q == "q1" else "y"}][:k]
    agent = lambda q, k: [{"chunk_id": "a" if q == "q1" else "b"}, {"chunk_id": "x"}][:k]
    r = compare_retrieval(single, agent, cases, ks=(1, 3))
    assert r["single"]["recall@1"] == 0.0
    assert r["single"]["recall@3"] == 0.5
    assert r["single"]["mrr"] == pytest.approx(0.25)
    assert r["agent"]["recall@1"] == 1.0
    assert r["agent"]["mrr"] == 1.0


def test_write_report(tmp_path):
    fl = filings(4)
    single = run_pipeline("single", make_gen({}), fl, judge_n=0)
    debate = run_pipeline("debate", make_gen({"T0": "bearish"}), fl, judge_n=0)
    summary = summarize({"single": single, "debate": debate}, fake_score({f"T{i}": 0.01 for i in range(4)}))
    ret = compare_retrieval(lambda q, k: [{"chunk_id": "a"}], lambda q, k: [{"chunk_id": "a"}],
                            [{"question": "q", "relevant_chunk_ids": ["a"]}])
    out = write_report({"summary": summary, "retrieval": ret, "config": {"rounds": 2}},
                       tmp_path / "sub" / "report.md")
    text = out.read_text()
    assert "| single |" in text and "| debate |" in text
    assert "48.44%" in text and "Small n" in text
    assert "Retrieval" in text and "McNemar" in text
