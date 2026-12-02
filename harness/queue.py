"""Job queue interface with a SQLite implementation (in-process worker) and an arq STUB.

Jobs are leased: the worker renews the lease while the job runs, so a worker that dies mid-run
leaves a `running` row whose lease expires, and the next `claim` re-delivers it (the agent resumes
from its checkpoints). Attempts are bounded. A run has at most one live job (queued, or running on
an unexpired lease; an expired one is `superseded` when a new job for its run is admitted), and
each claim gets its own owner token: a worker that has been taken over can no longer renew,
complete or fail the job. The queue cannot stop that worker's handler, so a job's side effects
are at-least-once. These guarantees are the SQLite queue's; arq has its own delivery rules.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger(__name__)


class DuplicateJob(RuntimeError):
    """The run already has a queued or running job."""


@dataclass(frozen=True)
class Job:
    id: str
    run_id: str
    payload: dict[str, Any]
    attempts: int
    owner: str  # unique to this claim: proof of holding the lease


class JobQueue(Protocol):
    def enqueue(self, run_id: str, payload: dict[str, Any]) -> str: ...
    def claim(self, worker_id: str, lease_s: float = 300.0) -> Job | None: ...
    def heartbeat(self, job: Job, lease_s: float = 300.0) -> bool: ...
    def complete(self, job: Job) -> bool: ...
    def fail(self, job: Job, error: str, retry: bool = True) -> bool: ...


class SQLiteJobQueue:
    def __init__(
        self,
        path: Path | str,
        max_attempts: int = 3,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path, self.max_attempts, self.clock = str(path), max_attempts, clock
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, run_id TEXT NOT NULL,"
                " payload TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL,"
                " lease_until REAL, worker TEXT, error TEXT, created REAL NOT NULL)"
            )
            c.execute("CREATE INDEX IF NOT EXISTS jobs_run ON jobs (run_id, status)")
            # lets claim's live-sibling probe seek the lease instead of scanning a run's rows
            c.execute(
                "CREATE INDEX IF NOT EXISTS jobs_run_lease ON jobs (run_id, status, lease_until)"
            )

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _refuse_if_live(self, c: sqlite3.Connection, run_id: str) -> None:
        """Call inside a write transaction, so the check and the write cannot be split.

        A running job whose lease has run out is not live: it is retired as `superseded` (its
        worker can no longer renew, complete or fail it) so the new job replaces it.
        """
        now = self.clock()
        if c.execute(
            "SELECT 1 FROM jobs WHERE run_id=? AND (status='queued' OR (status='running'"
            " AND lease_until >= ?))",
            (run_id, now),
        ).fetchone():
            raise DuplicateJob(f"run {run_id} already has a queued or running job")
        c.execute(
            "UPDATE jobs SET status='superseded', lease_until=NULL"
            " WHERE run_id=? AND status='running'",
            (run_id,),
        )

    def enqueue(self, run_id: str, payload: dict[str, Any]) -> str:
        jid = uuid.uuid4().hex[:16]
        with closing(self._conn()) as c:  # closing without COMMIT rolls back
            c.execute("BEGIN IMMEDIATE")
            self._refuse_if_live(c, run_id)
            c.execute(
                "INSERT INTO jobs VALUES (?,?,?,?,0,NULL,NULL,NULL,?)",
                (jid, run_id, json.dumps(payload), "queued", self.clock()),
            )
            c.execute("COMMIT")
        return jid

    def claim(self, worker_id: str, lease_s: float = 300.0) -> Job | None:
        with closing(self._conn()) as c:
            c.execute("BEGIN IMMEDIATE")
            now = self.clock()  # after the lock wait, so a lease that ran out meanwhile counts
            row = c.execute(
                "SELECT id, run_id, payload, attempts FROM jobs AS j WHERE (status='queued' "
                "OR (status='running' AND lease_until < ?)) AND NOT EXISTS ("
                # skip a run another job holds on a live lease (old versions queued duplicates)
                "SELECT 1 FROM jobs AS o WHERE o.run_id=j.run_id AND o.id<>j.id "
                "AND o.status='running' AND o.lease_until >= ?) ORDER BY created LIMIT 1",
                (now, now),
            ).fetchone()
            if row is None:
                c.execute("COMMIT")
                return None
            if row[3] >= self.max_attempts:  # lease expired too many times: give up
                c.execute(
                    "UPDATE jobs SET status='dead', error='max attempts' WHERE id=?",
                    (row[0],),
                )
                c.execute("COMMIT")
                return self.claim(worker_id, lease_s)
            owner = f"{worker_id}:{uuid.uuid4().hex}"
            c.execute(
                "UPDATE jobs SET status='running', attempts=attempts+1, lease_until=?, worker=? "
                "WHERE id=?",
                (now + lease_s, owner, row[0]),
            )
            c.execute("COMMIT")
        return Job(row[0], row[1], json.loads(row[2]), row[3] + 1, owner)

    def _update_owned(self, job: Job, sql: str, *values: Any) -> bool:
        """Run an UPDATE that only matches while this claim holds the job. True if it did."""
        with closing(self._conn()) as c:
            return c.execute(sql, (*values, job.id, job.owner)).rowcount == 1

    def heartbeat(self, job: Job, lease_s: float = 300.0) -> bool:
        return self._update_owned(
            job,
            "UPDATE jobs SET lease_until=? WHERE id=? AND status='running' AND worker=?",
            self.clock() + lease_s,
        )

    def complete(self, job: Job) -> bool:
        return self._update_owned(
            job,
            "UPDATE jobs SET status='done', lease_until=NULL"
            " WHERE id=? AND status='running' AND worker=?",
        )

    def fail(self, job: Job, error: str, retry: bool = True) -> bool:
        return self._update_owned(
            job,
            "UPDATE jobs SET status=CASE WHEN ? AND attempts < ? THEN 'queued' ELSE 'dead' END,"
            " error=?, lease_until=NULL WHERE id=? AND status='running' AND worker=?",
            retry, self.max_attempts, error[:300],
        )  # fmt: skip

    def dead_letters(self) -> list[dict[str, Any]]:
        """Jobs that exhausted their attempts (state `dead`): inspect, fix, then `requeue_dead`."""
        with closing(self._conn()) as c:
            rows = c.execute(
                "SELECT id, run_id, attempts, error FROM jobs WHERE status='dead' ORDER BY created"
            ).fetchall()
        return [{"id": a, "run_id": b, "attempts": n, "error": e} for a, b, n, e in rows]

    def requeue_dead(self, job_id: str) -> bool:
        """Give a dead job a fresh set of attempts. Its run resumes from its checkpoints."""
        with closing(self._conn()) as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute(
                "SELECT run_id FROM jobs WHERE id=? AND status='dead'", (job_id,)
            ).fetchone()
            if row is not None:
                self._refuse_if_live(c, row[0])
                c.execute(
                    "UPDATE jobs SET status='queued', attempts=0, error=NULL, lease_until=NULL"
                    " WHERE id=?",
                    (job_id,),
                )
            c.execute("COMMIT")
        return row is not None

    def status(self, job_id: str) -> dict[str, Any]:
        with closing(self._conn()) as c:
            row = c.execute(
                "SELECT status, attempts, error FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
        return {"status": row[0], "attempts": row[1], "error": row[2]} if row else {}


class Worker:
    """Pulls jobs one at a time, renewing the lease every third of `lease_s` while one runs.
    `request_stop()` (or SIGTERM via `install_signal_handlers`) stops it claiming new jobs; the
    job in hand is allowed to finish (up to `grace_s` in `run_forever`); if it does not, the
    renewals stop, its lease expires and another worker resumes the run from the last
    checkpoint. With `max_run_s`, renewals also stop once a job has run that long, so a handler
    that hangs while its heartbeat thread stays healthy cannot hold the run forever."""

    def __init__(
        self, queue: SQLiteJobQueue, handler: Callable[[dict[str, Any]], dict[str, Any]],
        worker_id: str = "w1", lease_s: float = 300.0, max_run_s: float | None = None,
    ) -> None:  # fmt: skip
        self.queue, self.handler, self.worker_id, self.lease_s = queue, handler, worker_id, lease_s
        self.max_run_s = max_run_s
        self._stop = threading.Event()
        self._abandoned = threading.Event()

    def request_stop(self) -> None:
        self._stop.set()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def run_once(self) -> bool:
        if self._stop.is_set():
            return False
        job = self.queue.claim(self.worker_id, self.lease_s)
        if job is None:
            return False
        done = threading.Event()
        deadline = None if self.max_run_s is None else time.monotonic() + self.max_run_s
        beat = threading.Thread(target=self._heartbeat, args=(job, done, deadline), daemon=True)
        beat.start()
        error: str | None = None
        try:
            self.handler(job.payload)
        except Exception as exc:  # the handler is the agent: it should not raise, but never trust
            error = f"{type(exc).__name__}: {exc}"
        finally:  # also on KeyboardInterrupt: an unfinished job must be allowed to expire
            done.set()
            beat.join()
        recorded = self.queue.complete(job) if error is None else self.queue.fail(job, error)
        if not recorded:
            log.warning("job %s: result ignored, this worker no longer holds it", job.id)
        return True

    def _heartbeat(self, job: Job, done: threading.Event, deadline: float | None = None) -> None:
        """Renew the lease until the job ends, is given up on, is taken over, or hits `deadline`."""
        while not done.wait(self.lease_s / 3):
            if self._abandoned.is_set():
                return
            if deadline is not None and time.monotonic() >= deadline:
                log.warning("job %s: ran past max_run_s; its lease will expire", job.id)
                return
            try:
                held = self.queue.heartbeat(job, self.lease_s)
            except sqlite3.Error:  # e.g. database locked: later beats can still save the lease
                log.warning("job %s: heartbeat failed, retrying", job.id, exc_info=True)
                continue
            if not held:
                log.warning("job %s: lease lost while still running", job.id)
                return

    def _step(self, box: list[bool]) -> None:
        box.append(self.run_once())

    def run_forever(self, poll_s: float = 1.0, grace_s: float = 30.0) -> int:
        """Loop until `request_stop()`. Returns the number of jobs finished. The in-flight job
        runs in a daemon thread so a stuck job cannot block shutdown past `grace_s`."""
        done = 0
        while not self._stop.is_set():
            box: list[bool] = []
            t = threading.Thread(target=self._step, args=(box,), daemon=True)
            t.start()
            while t.is_alive():
                t.join(0.1)
                if self._stop.is_set():
                    t.join(grace_s)  # drain the job in hand, then give up on it
                    break
            if t.is_alive():
                self._abandoned.set()  # stop renewing, or the job could never be re-delivered
                return done  # lease will expire; the run resumes elsewhere from its checkpoints
            if box and box[0]:
                done += 1
            elif not self._stop.wait(poll_s):
                continue
        return done

    def install_signal_handlers(self) -> None:
        import signal

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: self.request_stop())

    def run_until_empty(self, limit: int = 1000) -> int:
        n = 0
        while n < limit and self.run_once():
            n += 1
        return n
