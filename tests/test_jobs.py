"""The PostgreSQL work queue (DECISIONS.md P1-20) and the transcribe job around it, against a real database."""

import json
import subprocess
from datetime import timedelta
from types import SimpleNamespace

import psycopg
import pytest

from echo import db, jobs, transcribe

from .test_db import conn  # noqa: F401  (fixture)

pytestmark = pytest.mark.db


@pytest.fixture
def two(conn):  # noqa: F811
    """A second connection on the same test schema, for a second worker."""
    c2 = psycopg.connect(db.url())
    c2.execute("SET search_path TO test_echo, public")
    yield conn, c2
    c2.rollback()
    c2.close()


def test_queueing_the_same_work_twice_does_nothing(conn):  # noqa: F811
    assert jobs.enqueue(conn, "t", "a@p1", {"x": 1})
    assert not jobs.enqueue(conn, "t", "a@p1", {"x": 2})
    assert jobs.enqueue(conn, "t", "a@p2", {"x": 1})  # a new pipeline version is new work
    assert jobs.status(conn) == {"t": {"queued": 2}}


def test_two_workers_never_get_the_same_job(two):
    c1, c2 = two
    jobs.enqueue(c1, "t", "a", {})
    jobs.enqueue(c1, "t", "b", {})
    # worker 1 has locked the oldest row but not yet committed: worker 2 must skip it, not wait or take it
    c1.execute("SELECT id FROM jobs WHERE key = 'a' FOR UPDATE")
    j2 = jobs.claim(c2, ["t"], "w2")
    assert j2.key == "b"
    c1.rollback()
    j1 = jobs.claim(c1, ["t"], "w1")
    assert j1.key == "a" and j1.attempts == 1
    assert jobs.claim(c2, ["t"], "w2") is None
    assert jobs.claim(c1, ["other"], "w1") is None


def test_failed_jobs_are_retried_then_marked_failed(conn):  # noqa: F811
    jobs.enqueue(conn, "t", "a", {})
    for attempt in range(1, 4):
        j = jobs.claim(conn, ["t"], "w")
        assert j.attempts == attempt
        assert jobs.fail(conn, j, f"boom {attempt}") == ("failed" if attempt == 3 else "queued")
    assert jobs.claim(conn, ["t"], "w") is None
    assert jobs.errors(conn) == [("a", "failed", 3, "boom 3")]
    assert jobs.retry_failed(conn, "t") == 1
    j = jobs.claim(conn, ["t"], "w")
    jobs.complete(conn, j)
    assert jobs.status(conn) == {"t": {"done": 1}}


def test_jobs_of_a_worker_that_died_go_back_to_the_queue(conn):  # noqa: F811
    jobs.enqueue(conn, "t", "a", {})
    jobs.claim(conn, ["t"], "w")
    assert jobs.requeue_stale(conn, timedelta(hours=3)) == 0
    conn.execute("UPDATE jobs SET started_at = now() - interval '4 hours'")
    conn.commit()
    assert jobs.requeue_stale(conn, timedelta(hours=3)) == 1
    assert jobs.claim(conn, ["t"], "w").attempts == 2


# ---------- the transcribe job, with a fake WhisperX ----------

CFG = transcribe.TranscribeConfig(whisperx="3.8.6", model="medium", language="en", compute_type="int8", batch_size=8,
                                  prompt="Jensen Huang")


def test_pipeline_id_changes_with_any_setting():
    p = transcribe.pipeline(CFG)
    assert p.startswith("whisperx-3.8.6-medium-en-")
    assert transcribe.pipeline(CFG.model_copy(update={"prompt": None})) != p


def test_the_command_runs_whisperx_in_its_own_environment(tmp_path):
    cmd = transcribe.command(CFG, tmp_path / "a.m4a", tmp_path / "t.json", start=600, duration=60)
    assert cmd[:4] == ["uv", "run", "--isolated", "--no-project"] and "whisperx==3.8.6" in cmd
    assert json.loads(cmd[cmd.index("--params") + 1]) == CFG.params()
    assert cmd[-4:] == ["--start", "600", "--duration", "60"]


def test_run_reports_the_scripts_error_and_writes_nothing(tmp_path):
    def broken(cmd, **kw):
        return SimpleNamespace(returncode=1, stdout="", stderr="loading...\nRuntimeError: no audio stream")
    with pytest.raises(RuntimeError, match="no audio stream"):
        transcribe.run(CFG, tmp_path / "a.m4a", tmp_path / "t.json", runner=broken)


def test_do_job_writes_the_transcript_and_does_not_redo_it(tmp_path, monkeypatch):
    calls = []

    def fake(cmd, **kw):
        calls.append(cmd)
        out = cmd[cmd.index("--out") + 1]
        open(out, "w").write(json.dumps({"segments": []}))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr("echo.l0.store.RawStore.path_for", lambda self, sha: tmp_path / f"{sha}.m4a")
    pipe = transcribe.pipeline(CFG)
    job = jobs.Job(id=1, kind="transcribe", key=f"abc@{pipe}", attempts=1,
                   payload={"event_id": "e", "audio_sha256": "abc", "pipeline": pipe})
    out = transcribe.do_job(job, tmp_path, CFG, runner=fake)
    assert out == transcribe.output_path(tmp_path, "abc", pipe) and out.exists()
    transcribe.do_job(job, tmp_path, CFG, runner=fake)
    assert len(calls) == 1
    with pytest.raises(RuntimeError, match="pipeline"):
        transcribe.do_job(job, tmp_path, CFG.model_copy(update={"model": "large-v3"}), runner=fake)
