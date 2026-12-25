"""In-memory abuse limits for a single-process deployment.

- `RateLimiter`: sliding-window requests per minute per (bucket, client IP), bounded keys.
- `client_ip`: client address, from X-Forwarded-For only behind a trusted proxy.
- `Gate`: bounded concurrency with a bounded wait queue; callers beyond the queue are rejected
  immediately instead of piling up.
- `DailyBudget`: cap of paid VLM calls per UTC day across all clients.
"""

from __future__ import annotations

import asyncio
import ipaddress
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


class Busy(Exception):
    """Raised when a limit is exceeded; `retry_after` is in whole seconds."""

    def __init__(self, retry_after: int):
        super().__init__(retry_after)
        self.retry_after = max(1, retry_after)


DAY_S = 86_400


class DailyBudget:
    """Process-wide cap of paid calls per UTC day (`limit` ≤ 0 disables it). Thread-safe."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.time) -> None:
        self.limit = limit
        self._clock = clock
        self._lock = threading.Lock()
        self._day = -1
        self._used = 0

    def _roll(self) -> None:
        day = int(self._clock() // DAY_S)
        if day != self._day:
            self._day, self._used = day, 0

    def take(self) -> bool:
        """Consume one call; False (nothing consumed) when today's budget is used up."""
        if self.limit <= 0:
            return True
        with self._lock:
            self._roll()
            if self._used >= self.limit:
                return False
            self._used += 1
            return True

    def exhausted(self) -> bool:
        if self.limit <= 0:
            return False
        with self._lock:
            self._roll()
            return self._used >= self.limit

    def retry_after(self) -> int:
        """Whole seconds until the budget resets (next UTC midnight)."""
        return max(1, math.ceil(DAY_S - self._clock() % DAY_S))


class RateLimiter:
    """Sliding-window limiter with bounded memory.

    Keys are kept in least-recently-used order. Every call drops expired keys from the LRU end
    (incremental, never a full sweep) and, when more than `max_keys` remain, evicts the least
    recently used ones. An evicted active client simply starts a fresh window.
    """

    WINDOW_S = 60.0

    def __init__(self, max_keys: int = 10_000) -> None:
        if max_keys < 1:
            raise ValueError("max_keys must be at least 1")
        self.max_keys = max_keys
        self._hits: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._hits)

    def hit(
        self, bucket: str, client: str, limit: int, now: float | None = None
    ) -> None:
        """Record one request; raise `Busy` when `limit` per minute is exceeded (0 = off)."""
        if limit <= 0:
            return
        t = time.monotonic() if now is None else now
        key = (bucket, client)
        with self._lock:
            self._evict(t, keep=key)
            q = self._hits.get(key)
            if q is None:
                q = self._hits[key] = deque()
            else:
                self._hits.move_to_end(key)
            while q and q[0] <= t - self.WINDOW_S:
                q.popleft()
            if len(q) >= limit:
                raise Busy(math.ceil(q[0] + self.WINDOW_S - t))
            q.append(t)
            while len(self._hits) > self.max_keys:
                self._hits.popitem(last=False)

    def _evict(self, t: float, keep: tuple[str, str]) -> None:
        """Drop keys whose newest hit left the window, oldest-used first; stop at a live one."""
        while self._hits:
            k, q = next(iter(self._hits.items()))
            if k == keep or (q and q[-1] > t - self.WINDOW_S):
                return
            del self._hits[k]


def client_ip(
    peer: str | None,
    forwarded_for: list[str],
    trust_proxy: bool,
    trusted: Sequence[IPNetwork],
) -> str:
    """Client address used for rate limiting.

    `X-Forwarded-For` is honoured only when `trust_proxy` is on and the TCP peer is a trusted
    proxy. The chain is read right to left and the first address that is not a trusted proxy
    wins, so values a client prepends itself are ignored.
    """
    if peer is None:
        return "unknown"
    if not trust_proxy or not _is_trusted(peer, trusted):
        return peer
    hops = [h.strip() for v in forwarded_for for h in v.split(",") if h.strip()]
    candidate = peer
    for hop in reversed(hops):
        try:
            addr = ipaddress.ip_address(hop)
        except ValueError:
            break  # malformed entry: do not trust anything to the left of it
        if not any(addr in n for n in trusted):
            return str(addr)
        candidate = str(addr)
    return candidate


def parse_networks(values: Sequence[str]) -> list[IPNetwork]:
    """Parse trusted proxy IPs/CIDRs; raises ValueError naming the bad entry."""
    nets: list[IPNetwork] = []
    for v in values:
        try:
            nets.append(ipaddress.ip_network(v, strict=False))
        except ValueError as e:
            raise ValueError(f"invalid trusted proxy address {v!r}") from e
    return nets


def _is_trusted(host: str, trusted: Sequence[IPNetwork]) -> bool:
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(addr in n for n in trusted)


class Gate:
    """At most `concurrency` holders; at most `max_queue` waiters; others get `Busy`."""

    def __init__(self, concurrency: int, max_queue: int, retry_after: int):
        self._sem = asyncio.Semaphore(concurrency)
        self._waiting = 0
        self.max_queue = max_queue
        self.retry_after = retry_after

    @property
    def waiting(self) -> int:
        return self._waiting

    async def acquire(self) -> None:
        if self._sem.locked() and self._waiting >= self.max_queue:
            raise Busy(self.retry_after)
        self._waiting += 1
        try:
            await self._sem.acquire()
        finally:
            self._waiting -= 1

    def release(self) -> None:
        self._sem.release()
