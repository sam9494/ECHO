"""v3 transcription (DECISIONS.md P1-20): keynote audio → WhisperX word-timed transcripts, through the job queue.

Transcripts are derived files, not L0: data/derived/transcripts/<audio sha256>.<pipeline>.json, local only
(copyrighted text, like eval/results/raw). The pipeline id is part of each job key and file name, so changing
config/transcribe.yaml queues every recording again instead of mixing old and new transcripts.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import yaml
from pydantic import BaseModel

from echo import jobs
from echo.l0.manifest import Manifest
from echo.models import SourceKind

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config" / "transcribe.yaml"
SCRIPT = Path(__file__).parent / "whisperx_job.py"
KIND = "transcribe"


class TranscribeConfig(BaseModel):
    whisperx: str
    model: str
    language: str
    compute_type: str
    batch_size: int
    prompt: str | None = None

    def params(self) -> dict:
        return self.model_dump(exclude={"whisperx"})


def load_config(path: Path = CONFIG) -> TranscribeConfig:
    return TranscribeConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def pipeline(cfg: TranscribeConfig) -> str:
    """e.g. whisperx-3.8.6-medium-en-3f2a9c: version, model, language and a hash of all settings."""
    h = hashlib.sha256(json.dumps(cfg.model_dump(), sort_keys=True).encode()).hexdigest()[:6]
    return f"whisperx-{cfg.whisperx}-{cfg.model}-{cfg.language}-{h}"


def output_path(data_dir: Path, audio_sha256: str, pipe: str) -> Path:
    return data_dir / "derived" / "transcripts" / f"{audio_sha256}.{pipe}.json"


def command(cfg: TranscribeConfig, audio: Path, out: Path, start: float = 0.0, duration: float | None = None) -> list[str]:
    cmd = ["uv", "run", "--isolated", "--no-project", "--python", "3.12", "--with", f"whisperx=={cfg.whisperx}",
           "python", str(SCRIPT), "--audio", str(audio), "--out", str(out), "--params", json.dumps(cfg.params()),
           "--start", str(start)]
    return cmd + (["--duration", str(duration)] if duration is not None else [])


def run(cfg: TranscribeConfig, audio: Path, out: Path, start: float = 0.0, duration: float | None = None,
        runner: Callable = subprocess.run) -> Path:
    """Transcribe one file into out. Raises RuntimeError with the script's last output lines when it fails."""
    out.parent.mkdir(parents=True, exist_ok=True)
    p = runner(command(cfg, audio, out, start, duration), capture_output=True, text=True)
    if p.returncode != 0 or not out.exists():
        tail = "\n".join((p.stderr or p.stdout or "").strip().splitlines()[-15:])
        raise RuntimeError(f"whisperx exited {p.returncode}:\n{tail}")
    return out


def keynote_audio(data_dir: Path) -> list[tuple[str, str]]:
    """(event id, audio sha256) for every v0 keynote that has audio in L0."""
    return captioned_audio(data_dir, "v0")


def captioned_audio(data_dir: Path, kinds: str = "v0") -> list[tuple[str, str]]:
    """(event id, audio sha256) for every captioned event of these kinds (keynotes; v5b: also panels and
    conferences) that has audio in L0."""
    from echo.corpus import CAPTIONED, events_of
    from echo.registry import load_events

    ids = {e.id for e in events_of(load_events(), kinds) if e.kind in CAPTIONED}
    objs = Manifest(data_dir / "manifest.jsonl").read()
    return sorted((o.event_id, o.sha256) for o in objs if o.kind == SourceKind.AUDIO and o.event_id in ids)


def enqueue_keynotes(conn, data_dir: Path, cfg: TranscribeConfig) -> tuple[int, int]:
    """Queue one job per keynote recording. Returns (newly queued, keynotes with audio)."""
    pipe = pipeline(cfg)
    found = keynote_audio(data_dir)
    added = sum(jobs.enqueue(conn, KIND, f"{sha}@{pipe}", {"event_id": ev, "audio_sha256": sha, "pipeline": pipe})
                for ev, sha in found)
    return added, len(found)


def do_job(job: jobs.Job, data_dir: Path, cfg: TranscribeConfig, runner: Callable = subprocess.run) -> Path:
    """Run one transcribe job. A transcript already on disk for this pipeline is kept, not redone."""
    from echo.l0.store import RawStore

    if job.payload["pipeline"] != pipeline(cfg):
        raise RuntimeError(f"job is for pipeline {job.payload['pipeline']}, config is {pipeline(cfg)}")
    out = output_path(data_dir, job.payload["audio_sha256"], job.payload["pipeline"])
    if out.exists():
        return out
    return run(cfg, RawStore(data_dir).path_for(job.payload["audio_sha256"]), out, runner=runner)
