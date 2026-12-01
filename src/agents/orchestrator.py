"""Runs the debate: retrieve -> bull/bear (parallel) -> optional rebuttal ->
skeptic audit -> arbiter. Drop-in alternative to generate_signal().

Each agent can run on its own backend via AGENT_<NAME>_BACKEND (see config).
"""
from concurrent.futures import ThreadPoolExecutor

import config
from src.agents.analysts import AnalystAgent
from src.agents.arbiter import ArbiterAgent
from src.agents.retriever import RetrieverAgent
from src.agents.schemas import DebateTrace
from src.agents.skeptic import SkepticAgent
from src.generation.schema import Signal


def run_debate(ticker: str, fiscal_quarter: str | None = None, rounds: int = 2,
               retriever: RetrieverAgent | None = None) -> tuple[Signal, list[dict], DebateTrace]:
    """rounds=1: opening arguments only. rounds=2: plus one rebuttal each."""
    b = config.AGENT_BACKENDS
    retriever = retriever or RetrieverAgent(backend=b.get("retriever"))
    bull_agent = AnalystAgent("bull", backend=b.get("bull"))
    bear_agent = AnalystAgent("bear", backend=b.get("bear"))
    skeptic = SkepticAgent(backend=b.get("skeptic"))
    arbiter = ArbiterAgent(backend=b.get("arbiter"))

    chunks, queries = retriever.gather(ticker, fiscal_quarter=fiscal_quarter)
    if not chunks:
        raise ValueError(f"no chunks retrieved for {ticker} {fiscal_quarter}")
    label = f"{ticker} ({fiscal_quarter})" if fiscal_quarter else ticker

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_bull = pool.submit(bull_agent.argue, label, chunks)
        f_bear = pool.submit(bear_agent.argue, label, chunks)
        bull, bear = f_bull.result(), f_bear.result()

    bull_final, bear_final = bull, bear
    bull_reb = bear_reb = None
    if rounds >= 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(bull_agent.argue, label, chunks, bear)
            f2 = pool.submit(bear_agent.argue, label, chunks, bull)
            bull_reb, bear_reb = f1.result(), f2.result()
        bull_final, bear_final = bull_reb, bear_reb

    report = skeptic.audit(bull_final, bear_final, chunks)
    signal = arbiter.decide(ticker, bull_final, bear_final, report)

    trace = DebateTrace(
        ticker=ticker, fiscal_quarter=fiscal_quarter, queries=queries,
        chunk_ids=[c["chunk_id"] for c in chunks], bull=bull, bear=bear,
        bull_rebuttal=bull_reb, bear_rebuttal=bear_reb, skeptic=report, signal=signal,
    )
    return signal, chunks, trace
