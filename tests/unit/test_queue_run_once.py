"""One queued run must only ever be executing in one place."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from harness.queue import Job, SQLiteJobQueue, Worker
from tests.unit.test_queue import Clock


def wait_for(condition: Callable[[], bool], timeout_s: float = 5.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def lease_until(q: SQLiteJobQueue, job_id: str) -> float:
    with closing(sqlite3.connect(q.path)) as c:
        return float(c.execute("SELECT lease_until FROM jobs WHERE id=?", (job_id,)).fetchone()[0])


def claim_together(q: SQLiteJobQueue, n: int) -> list[Job]:
    """`n` workers call claim at the same instant; returns the jobs they were given."""
    barrier = threading.Barrier(n)
    got: list[Job | None] = []

    def claim(i: int) -> None:
        barrier.wait(10)
        got.append(SQLiteJobQueue(q.path, clock=q.clock).claim(f"w{i}"))

    threads = [threading.Thread(target=claim, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(got) == n
    return [j for j in got if j is not None]


def test_a_live_worker_keeps_its_job_past_the_lease(tmp_path: Path) -> None:
    clock = Clock()
    q = SQLiteJobQueue(tmp_path / "q.db", clock=clock)
    jid = q.enqueue("r1", {})
    started, release = threading.Event(), threading.Event()

    def long_job(payload: dict[str, Any]) -> dict[str, Any]:
        started.set()
        release.wait(30)
        return {}

    worker = Worker(q, long_job, worker_id="a", lease_s=0.3)
    t = threading.Thread(target=worker.run_once)
    t.start()
    try:
        assert started.wait(5)
        clock.t += 1000  # the job has now run far longer than one lease
        assert wait_for(lambda: lease_until(q, jid) > clock.t), "lease was not renewed"
        assert q.claim("b") is None
    finally:
        release.set()
        t.join(10)
    assert q.status(jid) == {"status": "done", "attempts": 1, "error": None}


def test_two_workers_never_claim_one_run_at_once(tmp_path: Path) -> None:
    q = SQLiteJobQueue(tmp_path / "q.db")
    q.enqueue("r1", {})
    with closing(sqlite3.connect(q.path)) as c, c:  # a second row, as older versions allowed
        c.execute(
            "INSERT INTO jobs SELECT 'dup', run_id, payload, status, attempts, lease_until,"
            " worker, error, created + 1 FROM jobs"
        )
    assert len(claim_together(q, 2)) == 1
