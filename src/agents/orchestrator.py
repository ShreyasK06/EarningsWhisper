"""Runs the debate: retrieve -> bull/bear (parallel) -> optional rebuttal ->
skeptic audit -> arbiter. Drop-in alternative to generate_signal().

Each agent can run on its own backend via AGENT_<NAME>_BACKEND (see config).
"""
from concurrent.futures import ThreadPoolExecutor

import config
from src.agents.analysts import AnalystAgent
from src.agents.arbiter import ArbiterAgent
from src.agents.market import MarketExpertAgent
from src.agents.market_data import load_price_context, render_context
from src.agents.retriever import RetrieverAgent
from src.agents.schemas import DebateTrace, PanelTrace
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


def run_panel(ticker: str, fiscal_quarter: str | None = None, rounds: int = 2,
              retriever: RetrieverAgent | None = None,
              price_context: dict | None = None) -> tuple[Signal, list[dict], PanelTrace]:
    """The panel: retrieve -> optimist, pessimist and market expert (parallel)
    -> optional optimist/pessimist rebuttal -> skeptic audits all three ->
    supervisor decides from verified evidence only.

    The optimist is the `bull` analyst and the pessimist the `bear` analyst.
    The market expert also reads pre-filing price data (see market_data.py).
    If the market expert fails, the panel degrades to the two-analyst debate.
    """
    b = config.AGENT_BACKENDS
    retriever = retriever or RetrieverAgent(backend=b.get("retriever"))
    bull_agent = AnalystAgent("bull", backend=b.get("bull"))
    bear_agent = AnalystAgent("bear", backend=b.get("bear"))
    market_agent = MarketExpertAgent(backend=b.get("market"))
    skeptic = SkepticAgent(backend=b.get("skeptic"))
    arbiter = ArbiterAgent(backend=b.get("arbiter"))

    chunks, queries = retriever.gather(ticker, fiscal_quarter=fiscal_quarter)
    if not chunks:
        raise ValueError(f"no chunks retrieved for {ticker} {fiscal_quarter}")
    label = f"{ticker} ({fiscal_quarter})" if fiscal_quarter else ticker
    price_ctx = price_context if price_context is not None else load_price_context(ticker, fiscal_quarter)

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_bull = pool.submit(bull_agent.argue, label, chunks)
        f_bear = pool.submit(bear_agent.argue, label, chunks)
        f_market = pool.submit(market_agent.view, label, chunks, render_context(price_ctx))
        bull, bear = f_bull.result(), f_bear.result()
        try:
            market = f_market.result()
        except Exception:
            market = None  # degrade to the two-analyst debate

    bull_final, bear_final = bull, bear
    bull_reb = bear_reb = None
    if rounds >= 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(bull_agent.argue, label, chunks, bear)
            f2 = pool.submit(bear_agent.argue, label, chunks, bull)
            bull_reb, bear_reb = f1.result(), f2.result()
        bull_final, bear_final = bull_reb, bear_reb

    report = skeptic.audit(bull_final, bear_final, chunks, market=market)
    signal = arbiter.decide(ticker, bull_final, bear_final, report, market=market)

    trace = PanelTrace(
        ticker=ticker, fiscal_quarter=fiscal_quarter, queries=queries,
        chunk_ids=[c["chunk_id"] for c in chunks], bull=bull, bear=bear,
        bull_rebuttal=bull_reb, bear_rebuttal=bear_reb, skeptic=report, signal=signal,
        market=market, price_context=price_ctx,
    )
    return signal, chunks, trace
