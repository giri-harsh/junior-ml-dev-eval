"""At most one live execution per run, with lease-based reclaim."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

import pytest

from harness.queue import DuplicateJob, Job, SQLiteJobQueue, Worker
from tests.unit.test_queue import Clock

REPO = Path(__file__).resolve().parents[2]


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


def test_a_second_live_job_for_a_run_is_refused(tmp_path: Path) -> None:
    clock = Clock()
    q = SQLiteJobQueue(tmp_path / "q.db", max_attempts=1, clock=clock)
    first = q.enqueue("r1", {})
    with pytest.raises(DuplicateJob):  # queued
        q.enqueue("r1", {})
    job = q.claim("w", lease_s=10)
    assert job and job.id == first
    with pytest.raises(DuplicateJob):  # running
        q.enqueue("r1", {})
    q.enqueue("r2", {})  # other runs are unaffected
    assert q.fail(job, "boom")  # dead: no longer live
    second = q.enqueue("r1", {})
    with pytest.raises(DuplicateJob):  # reviving the dead one would make two
        q.requeue_dead(first)
    assert q.status(first)["status"] == "dead" and q.status(second)["status"] == "queued"


def test_concurrent_enqueues_for_one_run_create_one_job(tmp_path: Path) -> None:
    q = SQLiteJobQueue(tmp_path / "q.db")
    barrier = threading.Barrier(8)
    made: list[str] = []

    def submit() -> None:
        barrier.wait(10)
        with suppress(DuplicateJob):
            made.append(SQLiteJobQueue(q.path).enqueue("r1", {}))

    threads = [threading.Thread(target=submit) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(made) == 1 and len(claim_together(q, 4)) == 1


@pytest.mark.parametrize("same_worker_id", [False, True])
def test_only_the_lease_owner_can_heartbeat_complete_or_fail(
    tmp_path: Path, same_worker_id: bool
) -> None:
    clock = Clock()
    q = SQLiteJobQueue(tmp_path / "q.db", clock=clock)
    jid = q.enqueue("r1", {})
    stale = q.claim("a", lease_s=60)
    clock.t += 61  # the lease expires and the job is taken over
    owner = q.claim("a" if same_worker_id else "b", lease_s=60)
    assert stale and owner and owner.id == stale.id == jid
    before = lease_until(q, jid)
    clock.t += 1
    assert q.heartbeat(stale, 60) is False and lease_until(q, jid) == before
    assert q.complete(stale) is False
    assert q.fail(stale, "late failure") is False
    assert q.status(jid) == {"status": "running", "attempts": 2, "error": None}
    assert q.heartbeat(owner, 60) is True and lease_until(q, jid) == clock.t + 60
    assert q.complete(owner) is True
    assert q.complete(owner) is False and q.fail(owner, "x") is False  # already finished
    assert q.status(jid)["status"] == "done"


def test_a_job_whose_worker_process_dies_is_reclaimed_by_one_worker(tmp_path: Path) -> None:
    db = tmp_path / "q.db"
    jid = SQLiteJobQueue(db).enqueue("r1", {})
    crash = (
        "import os, sys\n"
        "from harness.queue import SQLiteJobQueue, Worker\n"
        "Worker(SQLiteJobQueue(sys.argv[1]), lambda p: os._exit(7), lease_s=60).run_once()\n"
    )
    proc = subprocess.run([sys.executable, "-c", crash, str(db)], cwd=REPO, timeout=60)
    assert proc.returncode == 7
    q = SQLiteJobQueue(db)
    assert q.status(jid)["status"] == "running" and claim_together(q, 4) == []  # lease still held
    later = SQLiteJobQueue(db, clock=lambda: time.time() + 3600)  # after the lease has expired
    (again,) = claim_together(later, 4)
    assert again.id == jid and again.attempts == 2
    assert later.complete(again) and claim_together(later, 4) == []


def test_a_worker_that_gives_up_on_a_job_stops_renewing_its_lease(tmp_path: Path) -> None:
    clock = Clock()
    q = SQLiteJobQueue(tmp_path / "q.db", clock=clock)
    jid = q.enqueue("r1", {})
    started, release = threading.Event(), threading.Event()

    def stuck(payload: dict[str, Any]) -> dict[str, Any]:
        started.set()
        release.wait(30)
        return {}

    worker = Worker(q, stuck, worker_id="a", lease_s=0.3)
    t = threading.Thread(target=lambda: worker.run_forever(poll_s=0.05, grace_s=0.1))
    t.start()
    try:
        assert started.wait(5)
        worker.request_stop()
        t.join(5)
        assert not t.is_alive()
        time.sleep(0.5)  # let any beat already in flight land
        held = lease_until(q, jid)
        clock.t += 1000
        time.sleep(0.5)  # several heartbeat intervals
        assert lease_until(q, jid) == held
        again = q.claim("b", lease_s=60)
        assert again and again.id == jid
    finally:
        release.set()


def test_a_failing_heartbeat_does_not_stop_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    q = SQLiteJobQueue(tmp_path / "q.db")
    jid = q.enqueue("r1", {})
    beats: list[int] = []

    def locked(job: Job, lease_s: float) -> bool:
        beats.append(1)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(q, "heartbeat", locked)
    handler = lambda p: {} if wait_for(lambda: len(beats) >= 2) else None  # noqa: E731
    assert Worker(q, handler, lease_s=0.15).run_once() is True
    assert len(beats) >= 2 and q.status(jid)["status"] == "done"


def test_a_worker_that_lost_its_lease_stops_beating_and_records_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    q = SQLiteJobQueue(tmp_path / "q.db")
    jid = q.enqueue("r1", {})
    real, beats = q.heartbeat, list[bool]()

    def recorded(job: Job, lease_s: float) -> bool:
        beats.append(real(job, lease_s))
        return beats[-1]

    def taken_over(payload: dict[str, Any]) -> dict[str, Any]:
        with closing(sqlite3.connect(q.path)) as c, c:  # another claim now owns the row
            c.execute("UPDATE jobs SET worker='b:other'")
        assert wait_for(lambda: bool(beats))
        time.sleep(0.3)  # several heartbeat intervals
        return {}

    monkeypatch.setattr(q, "heartbeat", recorded)
    assert Worker(q, taken_over, lease_s=0.15).run_once() is True
    assert beats == [False]
    assert q.status(jid)["status"] == "running"  # the new owner's job is left alone


class _LockWait:
    """A connection whose BEGIN IMMEDIATE takes `wait_s` of (fake) time, as when it queues for
    the write lock behind another writer."""

    def __init__(self, conn: sqlite3.Connection, clock: Clock, wait_s: float) -> None:
        self._conn, self._clock, self._wait_s = conn, clock, wait_s

    def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
        cursor = self._conn.execute(sql, *args)
        if sql == "BEGIN IMMEDIATE":
            self._clock.t += self._wait_s
        return cursor

    def close(self) -> None:
        self._conn.close()


def test_claim_judges_leases_by_the_time_it_holds_the_write_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    q = SQLiteJobQueue(tmp_path / "q.db", clock=clock)
    jid = q.enqueue("r1", {})
    assert q.claim("a", lease_s=5)  # a's lease ends at t+5; a then dies
    clock.t += 3  # still live when b asks ...
    real = q._conn
    monkeypatch.setattr(q, "_conn", lambda: _LockWait(real(), clock, wait_s=10))
    job = q.claim("b", lease_s=5)  # ... but expired once b holds the lock
    assert job is not None and job.id == jid and job.attempts == 2


def test_an_expired_running_job_does_not_block_a_new_job_for_its_run(tmp_path: Path) -> None:
    clock = Clock()
    q = SQLiteJobQueue(tmp_path / "q.db", clock=clock)
    old = q.enqueue("r1", {})
    stale = q.claim("a", lease_s=5)
    assert stale
    with pytest.raises(DuplicateJob):  # still live
        q.enqueue("r1", {})
    clock.t += 10  # a died; its lease ran out
    new = q.enqueue("r1", {"resume": True})
    assert q.status(old)["status"] == "superseded"
    assert not q.heartbeat(stale) and not q.complete(stale) and not q.fail(stale, "late")
    job = q.claim("b")
    assert job and job.id == new and q.claim("c") is None  # one live job, the new one


def test_an_expired_running_job_does_not_block_requeueing_a_dead_one(tmp_path: Path) -> None:
    clock = Clock()
    q = SQLiteJobQueue(tmp_path / "q.db", clock=clock)
    dead = q.enqueue("r1", {})
    with closing(sqlite3.connect(q.path)) as c, c:  # dead job plus an older version's live row
        c.execute("UPDATE jobs SET status='dead' WHERE id=?", (dead,))
        c.execute(
            "INSERT INTO jobs VALUES ('old', 'r1', '{}', 'running', 1, ?, 'x:1', NULL, 0)",
            (clock.t + 5,),
        )
    with pytest.raises(DuplicateJob):
        q.requeue_dead(dead)
    clock.t += 10
    assert q.requeue_dead(dead)
    assert q.status("old")["status"] == "superseded" and q.status(dead)["status"] == "queued"


def _claim_steps(tmp_path: Path, siblings: int, monkeypatch: pytest.MonkeyPatch) -> int:
    """SQLite VM steps for one claim over `siblings` expired legacy rows and one live row."""
    clock = Clock()
    q = SQLiteJobQueue(tmp_path / f"q{siblings}.db", clock=clock)
    with closing(sqlite3.connect(q.path)) as c, c:
        c.executemany(
            "INSERT INTO jobs VALUES (?, 'r1', '{}', 'running', 1, ?, 'x', NULL, ?)",
            [(f"old{i:05d}", clock.t - 1, i) for i in range(siblings)],
        )
        c.execute(  # the live lease sits last in index order
            "INSERT INTO jobs VALUES ('live', 'r1', '{}', 'running', 1, ?, 'y', NULL, ?)",
            (clock.t + 100, siblings),
        )
    steps = [0]
    real = q._conn

    def counted() -> sqlite3.Connection:
        conn = real()
        conn.set_progress_handler(lambda: steps.__setitem__(0, steps[0] + 1) or 0, 1)
        return conn

    monkeypatch.setattr(q, "_conn", counted)
    assert q.claim("w") is None  # every expired row is blocked by the live one
    return steps[0]


def test_claim_cost_grows_linearly_with_legacy_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    small = _claim_steps(tmp_path, 40, monkeypatch)
    large = _claim_steps(tmp_path, 160, monkeypatch)
    assert large / small < 8, (small, large)  # 4x rows: about 4x linear, 16x quadratic


def test_a_job_past_max_run_s_stops_being_renewed_and_can_be_recovered(tmp_path: Path) -> None:
    q = SQLiteJobQueue(tmp_path / "q.db")
    jid = q.enqueue("r1", {})
    started, release = threading.Event(), threading.Event()

    def stuck(payload: dict[str, Any]) -> dict[str, Any]:
        started.set()
        release.wait(30)  # blocked: makes no progress, but its heartbeat thread is healthy
        return {}

    worker = Worker(q, stuck, worker_id="a", lease_s=0.3, max_run_s=0.6)
    t = threading.Thread(target=worker.run_once)
    t.start()
    try:
        assert started.wait(5)
        got: list[Job | None] = []
        assert wait_for(lambda: got.append(q.claim("b")) or got[-1] is not None)
        job = got[-1]
        assert job is not None and job.id == jid and job.attempts == 2
    finally:
        release.set()
        t.join(10)
