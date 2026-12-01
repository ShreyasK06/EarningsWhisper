"""Hard spend cap for paid LLM calls.

Every Claude call is checked against a persisted running total *before* it is
sent and recorded from `response.usage` after. Once the cap is reached every
further call raises BudgetExceeded, so a loop or a flood of users can't spend
past the credit you set. Costs are computed locally from published per-token
prices, so the cap is deliberately set below the real credit balance (see
ANTHROPIC_BUDGET_USD) to leave margin for estimation error.
"""
import json
import threading
from datetime import date
from pathlib import Path

# USD per 1M tokens (input, output). Source: Anthropic published pricing.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
# Unknown model: price at the most expensive known rate so the cap errs safe.
FALLBACK_PRICE = (4.00, 20.00)

_lock = threading.Lock()


class BudgetExceeded(RuntimeError):
    pass


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    inp, out = PRICES.get(model, FALLBACK_PRICE)
    return (input_tokens * inp + output_tokens * out) / 1_000_000


class BudgetGuard:
    def __init__(self, path: Path, cap_usd: float):
        self.path = Path(path)
        self.cap_usd = cap_usd

    def _load(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {"spent_usd": 0.0, "calls": 0, "by_model": {}, "updated": ""}

    def spent(self) -> float:
        return self._load()["spent_usd"]

    def remaining(self) -> float:
        return max(0.0, self.cap_usd - self.spent())

    def check(self) -> None:
        if self.cap_usd <= 0:
            return  # cap disabled
        with _lock:
            spent = self._load()["spent_usd"]
        if spent >= self.cap_usd:
            raise BudgetExceeded(
                f"LLM budget exhausted: ${spent:.4f} spent of ${self.cap_usd:.2f} cap"
            )

    def record(self, model: str, input_tokens: int, output_tokens: int) -> float:
        c = cost_usd(model, input_tokens, output_tokens)
        with _lock:
            data = self._load()
            data["spent_usd"] = round(data["spent_usd"] + c, 6)
            data["calls"] += 1
            data["by_model"][model] = round(data["by_model"].get(model, 0.0) + c, 6)
            data["updated"] = date.today().isoformat()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return c
