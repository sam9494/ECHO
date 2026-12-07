"""Transcribe one audio file with WhisperX: faster-whisper, then wav2vec2 forced alignment (word times).

A standalone script: it runs in its own environment because WhisperX needs torch 2.8 and the project has
torch 2.15 (DECISIONS.md P1-20). It must not import echo. echo.transcribe runs it like this:
    uv run --isolated --no-project --with whisperx==3.8.6 python whisperx_job.py \
        --audio A.m4a --out T.json --params '{"model": "medium", ...}' [--start S --duration D]
Writes JSON: params, package versions, duration, and segments with word times (seconds on the full file).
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
    ap.add_argument("--params", required=True, help="JSON: model, language, compute_type, batch_size, prompt")
    ap.add_argument("--start", type=float, default=0.0, help="seconds; for trial runs on a clip")
    ap.add_argument("--duration", type=float, default=None, help="seconds; default: to the end")
    a = ap.parse_args()
    p = json.loads(a.params)

    import whisperx

    t0 = time.monotonic()
    audio = whisperx.load_audio(a.audio)
    total_s = len(audio) / SR
    lo = int(a.start * SR)
    hi = len(audio) if a.duration is None else min(len(audio), lo + int(a.duration * SR))
    clip = audio[lo:hi]

    asr_options = {"initial_prompt": p["prompt"]} if p.get("prompt") else {}
    asr = whisperx.load_model(p["model"], "cpu", compute_type=p["compute_type"], language=p["language"],
                              asr_options=asr_options)
    res = asr.transcribe(clip, batch_size=p["batch_size"], language=p["language"])
    t_asr = time.monotonic() - t0
    align_model, meta = whisperx.load_align_model(p["language"], "cpu")
    res = whisperx.align(res["segments"], align_model, meta, clip, "cpu", return_char_alignments=False)
    t_all = time.monotonic() - t0

    def f(x):
        return None if x is None else round(float(x) + a.start, 3)  # numpy floats; times on the full file

    segments = [{"start": f(s.get("start")), "end": f(s.get("end")), "text": s.get("text", "").strip(),
                 "words": [{"word": w["word"], "start": f(w.get("start")), "end": f(w.get("end")),
                            "score": None if w.get("score") is None else round(float(w["score"]), 3)}
                           for w in s.get("words", [])]}
                for s in res["segments"]]
    doc = {
        "params": p, "start_s": a.start, "clip_s": round(len(clip) / SR, 3), "audio_s": round(total_s, 3),
        "versions": {k: version(k) for k in ["whisperx", "faster-whisper", "ctranslate2", "torch", "torchaudio", "transformers"]},
        "python": sys.version.split()[0],
        "seconds": {"transcribe": round(t_asr, 1), "total": round(t_all, 1)},
        "segments": segments,
    }
    tmp = Path(a.out).with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, a.out)  # a stopped run never leaves a half-written transcript


if __name__ == "__main__":
    main()
