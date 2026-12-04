"""Run the agent panel once for each ticker's latest quarter and save the signal
and debate log to data/panels.json, so the chat's "agent panel" mode answers
those instantly and for free.

    LLM_BACKEND=claude python scripts/precompute_panels.py [TICKER ...]

Resumable: tickers already in the file are skipped (pass --force to redo).
A failed ticker is reported and skipped; the rest still run.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.main import latest_fiscal_quarter  # same quarter the chat uses
from config import TICKERS
from src.agents.orchestrator import run_panel
from src.agents.panel_log import build_log, load_panel, save_panel


def main(argv: list[str]) -> int:
    force = "--force" in argv
    wanted = [a for a in argv if not a.startswith("--")] or TICKERS
    failed = []
    for ticker in wanted:
        quarter = latest_fiscal_quarter(ticker)
        if quarter is None:
            print(f"{ticker}: no ingested filing, skipped")
            continue
        if not force and load_panel(ticker, quarter) is not None:
            print(f"{ticker} {quarter}: already done")
            continue
        t0 = time.time()
        try:
            signal, _chunks, trace = run_panel(ticker, quarter)
        except Exception as e:
            failed.append(ticker)
            print(f"{ticker} {quarter}: FAILED {type(e).__name__}: {str(e)[:150]}")
            continue
        save_panel(ticker, quarter, signal.model_dump(), build_log(trace))
        print(f"{ticker} {quarter}: {signal.signal} ({signal.confidence:.2f}) in {time.time() - t0:.0f}s")
    print(f"done; failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
