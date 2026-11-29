from __future__ import annotations

import pytest

from harness.security.ratelimit import RateLimiter


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def test_bucket_allows_a_burst_then_refills_over_time() -> None:
    c = Clock()
    rl = RateLimiter(3, 60.0, clock=c)  # 3 per minute = one token / 20 s
    assert [rl.allow("a") for _ in range(4)] == [True, True, True, False]
    assert 19 < rl.retry_after("a") <= 20
    c.t += 20
    assert rl.allow("a") and not rl.allow("a")
    c.t += 600
    assert [rl.allow("a") for _ in range(4)] == [True, True, True, False]  # capped at capacity


def test_keys_are_independent_and_config_is_validated() -> None:
    rl = RateLimiter(1, 60.0, clock=Clock())
    assert rl.allow("a") and not rl.allow("a") and rl.allow("b")
    with pytest.raises(ValueError):
        RateLimiter(0, 10.0)


def test_retry_after_counts_the_time_already_waited() -> None:
    c = Clock()
    rl = RateLimiter(1, 60.0, clock=c)
    assert rl.allow("a") and rl.retry_after("a") == pytest.approx(60)
    c.t += 45
    assert rl.retry_after("a") == pytest.approx(15)
    c.t += 15
    assert rl.retry_after("a") == 0 and rl.allow("a")


def test_remaining_reports_whole_requests_and_does_not_spend_any() -> None:
    c = Clock()
    rl = RateLimiter(3, 60.0, clock=c)
    assert rl.remaining("a") == 3 and len(rl) == 0
    assert rl.allow("a") and rl.remaining("a") == 2 and rl.remaining("a") == 2
    c.t += 10  # half a token: not a whole request yet
    assert rl.remaining("a") == 2
    c.t += 10
    assert rl.remaining("a") == 3


def test_idle_buckets_are_dropped_without_changing_decisions() -> None:
    c = Clock()
    rl = RateLimiter(2, 60.0, clock=c)
    for key in ("a", "b", "c"):
        assert rl.allow(key)
    c.t += 30
    assert rl.allow("c") and len(rl) == 3  # nothing has been idle for a whole window
    c.t += 30
    assert rl.allow("d") and len(rl) == 2  # a and b are gone, c was used 30 s ago
    assert [rl.allow("a") for _ in range(3)] == [True, True, False]  # full again, as before
    assert [rl.allow("c") for _ in range(3)] == [True, True, False]
