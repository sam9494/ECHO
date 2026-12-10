"""v5a speaker diarization (DECISIONS.md P1-40): keynote audio → who spoke when, through the job queue.

Same shape as transcription: derived files, local only, at data/derived/diarization/<audio sha256>.<pipeline>.json.
The pipeline id is part of each job key and file name, so changing config/diarize.yaml queues every recording again.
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
from echo.transcribe import ROOT, captioned_audio

CONFIG = ROOT / "config" / "diarize.yaml"
SCRIPT = Path(__file__).parent / "diarize_job.py"
KIND = "diarize"


class DiarizeConfig(BaseModel):
    whisperx: str
    model: str
    device: str = "cpu"

    def params(self) -> dict:
        return self.model_dump(exclude={"whisperx"})


def load_config(path: Path = CONFIG) -> DiarizeConfig:
    return DiarizeConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def pipeline(cfg: DiarizeConfig) -> str:
    """e.g. pyannote-community-1-3f2a9c: the model and a hash of all settings (the device included)."""
    h = hashlib.sha256(json.dumps(cfg.model_dump(), sort_keys=True).encode()).hexdigest()[:6]
    return f"pyannote-{cfg.model.rsplit('/', 1)[-1].removeprefix('speaker-diarization-')}-{h}"


def output_path(data_dir: Path, audio_sha256: str, pipe: str) -> Path:
    return data_dir / "derived" / "diarization" / f"{audio_sha256}.{pipe}.json"


def command(cfg: DiarizeConfig, audio: Path, out: Path, start: float = 0.0, duration: float | None = None) -> list[str]:
    cmd = ["uv", "run", "--isolated", "--no-project", "--python", "3.12", "--with", f"whisperx=={cfg.whisperx}",
           "python", str(SCRIPT), "--audio", str(audio), "--out", str(out), "--params", json.dumps(cfg.params()),
           "--start", str(start)]
    return cmd + (["--duration", str(duration)] if duration is not None else [])


def run(cfg: DiarizeConfig, audio: Path, out: Path, start: float = 0.0, duration: float | None = None,
        runner: Callable = subprocess.run) -> Path:
    """Diarize one file into out. Raises RuntimeError with the script's last output lines when it fails."""
    out.parent.mkdir(parents=True, exist_ok=True)
    p = runner(command(cfg, audio, out, start, duration), capture_output=True, text=True)
    if p.returncode != 0 or not out.exists():
        tail = "\n".join((p.stderr or p.stdout or "").strip().splitlines()[-15:])
        raise RuntimeError(f"diarization exited {p.returncode}:\n{tail}")
    return out


def enqueue_keynotes(conn, data_dir: Path, cfg: DiarizeConfig, only: list[str] | None = None,
                     kinds: str = "v0") -> tuple[int, int]:
    """Queue one job per recording: keynotes (v0), or with kinds="v5b" also panels and conferences (only: these
    event ids). Returns (newly queued, recordings found)."""
    pipe = pipeline(cfg)
    found = [(ev, sha) for ev, sha in captioned_audio(data_dir, kinds) if not only or ev in only]
    added = sum(jobs.enqueue(conn, KIND, f"{sha}@{pipe}", {"event_id": ev, "audio_sha256": sha, "pipeline": pipe})
                for ev, sha in found)
    return added, len(found)


def do_job(job: jobs.Job, data_dir: Path, cfg: DiarizeConfig, runner: Callable = subprocess.run) -> Path:
    """Run one diarize job. A file already on disk for this pipeline is kept, not redone."""
    from echo.l0.store import RawStore

    if job.payload["pipeline"] != pipeline(cfg):
        raise RuntimeError(f"job is for pipeline {job.payload['pipeline']}, config is {pipeline(cfg)}")
    out = output_path(data_dir, job.payload["audio_sha256"], job.payload["pipeline"])
    if out.exists():
        return out
    return run(cfg, RawStore(data_dir).path_for(job.payload["audio_sha256"]), out, runner=runner)


def load(data_dir: Path, cfg: DiarizeConfig | None = None, kinds: str = "v0") -> dict[str, dict]:
    """event id → its diarization doc, for every keynote (v5b: also panel and conference) that has one on disk
    for the current pipeline."""
    pipe = pipeline(cfg or load_config())
    out = {}
    for ev, sha in captioned_audio(data_dir, kinds):
        p = output_path(data_dir, sha, pipe)
        if p.exists():
            out[ev] = json.loads(p.read_text(encoding="utf-8"))
    return out
