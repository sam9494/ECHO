"""A small work queue in PostgreSQL (DECISIONS.md P1-20, 02 report hypothesis 3).

Workers claim jobs with SELECT ... FOR UPDATE SKIP LOCKED: a row one worker has locked is skipped by the
others, so two workers never run the same job. Each job has a key (what it works on, e.g. a source sha256
plus the pipeline version), unique per kind, so queueing the same work twice does nothing.
A failed job goes back to the queue until it has been tried max_attempts times. A job whose worker died
stays 'running'; requeue_stale() puts it back after a time limit.
No scheduling, priorities or dependencies between jobs (DEBT.md D-028).
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from psycopg.types.json import Jsonb
from pydantic import BaseModel

MAX_ATTEMPTS = 3


class Job(BaseModel):
    id: int
    kind: str
    key: str
    payload: dict[str, Any]
    attempts: int


def enqueue(conn, kind: str, key: str, payload: dict) -> bool:
    """Queue a job. False if a job with this kind and key already exists, whatever its status."""
    row = conn.execute(
        "INSERT INTO jobs (kind, key, payload) VALUES (%s, %s, %s) ON CONFLICT (kind, key) DO NOTHING RETURNING id",
        (kind, key, Jsonb(payload)),
    ).fetchone()
    conn.commit()
    return row is not None


def claim(conn, kinds: list[str], worker: str) -> Job | None:
    """Take the oldest queued job of these kinds and mark it running, or None if there is none free."""
    row = conn.execute(
        """
        UPDATE jobs SET status = 'running', attempts = attempts + 1, worker = %(worker)s,
                        started_at = now(), finished_at = NULL
        WHERE id = (
            SELECT id FROM jobs WHERE status = 'queued' AND kind = ANY(%(kinds)s)
            ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED
        )
        RETURNING id, kind, key, payload, attempts
        """,
        {"kinds": kinds, "worker": worker},
    ).fetchone()
    conn.commit()
    return Job(id=row[0], kind=row[1], key=row[2], payload=row[3], attempts=row[4]) if row else None


def complete(conn, job: Job) -> None:
    conn.execute("UPDATE jobs SET status = 'done', error = NULL, finished_at = now() WHERE id = %s", (job.id,))
    conn.commit()


def fail(conn, job: Job, error: str, max_attempts: int = MAX_ATTEMPTS) -> str:
    """Record the error. The job goes back to the queue, or is marked failed after max_attempts tries.
    Returns the new status."""
    status = "failed" if job.attempts >= max_attempts else "queued"
    conn.execute("UPDATE jobs SET status = %s, error = %s, finished_at = now() WHERE id = %s",
                 (status, error[:4000], job.id))
    conn.commit()
    return status


def requeue_stale(conn, older_than: timedelta) -> int:
    """Put back running jobs started longer ago than older_than: their worker died or was stopped."""
    n = conn.execute(
        "UPDATE jobs SET status = 'queued', error = 'requeued: worker stopped mid-job' "
        "WHERE status = 'running' AND started_at < now() - %s",
        (older_than,),
    ).rowcount
    conn.commit()
    return n


def retry_failed(conn, kind: str) -> int:
    """Give failed jobs of a kind a fresh set of attempts."""
    n = conn.execute("UPDATE jobs SET status = 'queued', attempts = 0 WHERE kind = %s AND status = 'failed'", (kind,)).rowcount
    conn.commit()
    return n


def status(conn) -> dict[str, dict[str, int]]:
    """kind → status → count."""
    out: dict[str, dict[str, int]] = {}
    for kind, st, n in conn.execute("SELECT kind, status, count(*) FROM jobs GROUP BY 1, 2 ORDER BY 1, 2"):
        out.setdefault(kind, {})[st] = n
    return out


def errors(conn, kind: str | None = None) -> list[tuple[str, str, int, str]]:
    """(key, status, attempts, error) of jobs that have an error."""
    return conn.execute(
        "SELECT key, status, attempts, error FROM jobs WHERE error IS NOT NULL AND (%(k)s::text IS NULL OR kind = %(k)s) ORDER BY id",
        {"k": kind},
    ).fetchall()
