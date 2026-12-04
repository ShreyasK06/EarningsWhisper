"""Abuse protection for a publicly hosted backend.

Every /chat call can spend real API credit, so a public deployment needs a
per-client rate limit, a global daily cap, a cache for repeated questions, and
bounded memory. All state is in-process (a restart resets it); the provider
console's spend limit is the real backstop.
"""
import os
import time
from collections import OrderedDict, deque

PER_IP_LIMIT = int(os.getenv("RATE_LIMIT_PER_IP", "20"))  # requests per window
WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "3600"))
DAILY_CAP = int(os.getenv("RATE_LIMIT_DAILY_CAP", "300"))  # requests per day, all clients
PANEL_PER_IP = int(os.getenv("RATE_LIMIT_PANEL_PER_IP", "5"))  # live multi-agent runs per window
PANEL_DAILY_CAP = int(os.getenv("RATE_LIMIT_PANEL_DAILY_CAP", "60"))
MAX_MESSAGE_CHARS = 500
MAX_SESSIONS = 1000
MAX_CACHE = 500


class RateLimited(Exception):
    def __init__(self, message: str, retry_after: int):
        super().__init__(message)
        self.retry_after = retry_after


class RateLimiter:
    def __init__(self, per_ip=PER_IP_LIMIT, window=WINDOW_SECONDS, daily_cap=DAILY_CAP, clock=time.time):
        self.per_ip, self.window, self.daily_cap, self.clock = per_ip, window, daily_cap, clock
        self.hits: dict[str, deque] = {}
        self.day_start = clock()
        self.day_count = 0

    def check(self, client_id: str) -> None:
        now = self.clock()
        if now - self.day_start >= 86400:
            self.day_start, self.day_count = now, 0
        if self.day_count >= self.daily_cap:
            raise RateLimited("Daily request limit reached for this demo. Try again tomorrow.",
                              int(86400 - (now - self.day_start)))
        q = self.hits.setdefault(client_id, deque())
        while q and now - q[0] >= self.window:
            q.popleft()
        if len(q) >= self.per_ip:
            raise RateLimited("Too many requests. Please wait before sending more.",
                              int(self.window - (now - q[0])) + 1)
        q.append(now)
        self.day_count += 1
        if len(self.hits) > 10_000:  # drop idle clients so memory stays bounded
            for k in [k for k, v in self.hits.items() if not v or now - v[-1] >= self.window]:
                del self.hits[k]


class BoundedCache:
    """Small LRU. Used for repeated questions and per-filing signals."""

    def __init__(self, maxsize=MAX_CACHE):
        self.maxsize, self.data = maxsize, OrderedDict()

    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)
            return self.data[key]
        return None

    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        while len(self.data) > self.maxsize:
            self.data.popitem(last=False)


def client_ip(headers, peer: str | None) -> str:
    """Hugging Face Spaces and most hosts sit behind a proxy that sets
    X-Forwarded-For; the first entry is the original client."""
    fwd = headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or peer or "unknown"
