"""Speaker diarization of one audio file with pyannote (through WhisperX), plus one voice embedding per speaker.

A standalone script, like whisperx_job.py: it runs in its own environment and must not import echo.
    uv run --isolated --no-project --with whisperx==3.8.6 python diarize_job.py \
        --audio A.m4a --out D.json --params '{"model": "...", "device": "mps"}' [--start S --duration D]
Writes JSON: params, versions, durations, turns [{start, end, speaker}] (seconds on the full file) and
embeddings {speaker: [floats]}. Needs HF_TOKEN in the environment (the model's licence was accepted, D-001).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

SR = 16_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", required=True, help="JSON: model, device")
    ap.add_argument("--start", type=float, default=0.0, help="seconds; for trial runs on a clip")
    ap.add_argument("--duration", type=float, default=None, help="seconds; default: to the end")
    a = ap.parse_args()
    p = json.loads(a.params)
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set")

    import whisperx
    from whisperx.diarize import DiarizationPipeline

    t0 = time.monotonic()
    audio = whisperx.load_audio(a.audio)
    total_s = len(audio) / SR
    lo = int(a.start * SR)
    hi = len(audio) if a.duration is None else min(len(audio), lo + int(a.duration * SR))
    clip = audio[lo:hi]

    device = p.get("device", "cpu")
    try:
        df, emb = DiarizationPipeline(model_name=p["model"], token=token, device=device)(clip, return_embeddings=True)
    except Exception as e:  # noqa: BLE001 - MPS gaps in pyannote: fall back to CPU, as in the PoC
        print(f"diarization on {device} failed ({type(e).__name__}: {e}); retrying on cpu", file=sys.stderr, flush=True)
        device = "cpu"
        df, emb = DiarizationPipeline(model_name=p["model"], token=token, device="cpu")(clip, return_embeddings=True)

    turns = [{"start": round(float(r.start) + a.start, 3), "end": round(float(r.end) + a.start, 3), "speaker": str(r.speaker)}
             for r in df.itertuples()]
    doc = {
        "params": p, "device": device, "start_s": a.start, "clip_s": round(len(clip) / SR, 3),
        "audio_s": round(total_s, 3),
        "versions": {k: version(k) for k in ["whisperx", "pyannote.audio", "torch"]},
        "python": sys.version.split()[0],
        "seconds": round(time.monotonic() - t0, 1),
        "turns": turns,
        "embeddings": {k: [round(float(x), 6) for x in v] for k, v in (emb or {}).items()},
    }
    tmp = Path(a.out).with_suffix(".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    os.replace(tmp, a.out)  # a stopped run never leaves a half-written file


if __name__ == "__main__":
    main()
