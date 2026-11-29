"""Small in-process token-bucket rate limiter (one bucket per key), injectable clock.

Used on the runs API: a single admin can still hammer POST /v1/runs by accident (or a stolen
cookie can), and each run costs real compute. In-process only: one limiter per API process
(documented limit; a shared store would be needed behind several replicas).

Buckets left idle for a whole window are full again, so they are dropped: forgetting one changes
no decision and keeps memory bounded when keys are client addresses.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class RateLimiter:
    def __init__(
        self, capacity: int, per_seconds: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if capacity < 1 or per_seconds <= 0:
            raise ValueError("capacity >= 1 and per_seconds > 0 required")
        self.capacity, self.window = capacity, per_seconds
        self.rate = capacity / per_seconds
        self.clock = clock
        self._state: dict[str, tuple[float, float]] = {}  # key -> (tokens, last)
        self._lock = threading.Lock()
        self._next_sweep = float("-inf")

    def __len__(self) -> int:
        """Number of buckets currently held."""
        return len(self._state)

    def allow(self, key: str) -> bool:
        now = self.clock()
        tokens = self._refilled(key, now)
        allowed = tokens >= 1.0
        with self._lock:
            self._sweep(now)
            self._state[key] = (tokens - 1.0 if allowed else tokens, now)
        return allowed

    def remaining(self, key: str) -> int:
        """Whole requests `key` could make right now."""
        return int(self._refilled(key, self.clock()))

    def retry_after(self, key: str) -> float:
        """Seconds until `key` has a whole token again (0 if it has one now)."""
        return max(0.0, (1.0 - self._refilled(key, self.clock())) / self.rate)

    def _refilled(self, key: str, now: float) -> float:
        """Tokens `key` holds at `now`; an unknown key starts with a full bucket."""
        bucket = self._state.get(key)
        if bucket is None:
            return float(self.capacity)
        tokens, last = bucket
        return min(float(self.capacity), tokens + (now - last) * self.rate)

    def _sweep(self, now: float) -> None:
        """Drop idle buckets, at most once per window. The caller holds the lock."""
        if now < self._next_sweep:
            return
        self._next_sweep = now + self.window
        idle = [k for k, (_, last) in self._state.items() if now - last >= self.window]
        for k in idle:
            del self._state[k]
