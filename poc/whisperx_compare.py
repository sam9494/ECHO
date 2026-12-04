"""Phase 0 PoC: does WhisperX fix the timing gap (DEBT D-007) and tell speakers apart (D-001)?

Part 1, timing: the same 10 Quantum Day sentences as transcribe_compare.py, transcribed with
WhisperX (faster-whisper + wav2vec2 forced alignment), scored the same two ways.
Part 2, speakers and speed: the first N minutes of the recording through the full pipeline
(transcribe, align, pyannote diarization), timed stage by stage.

WhisperX is not a project dependency. Run it from a separate environment:
    python poc/whisperx_compare.py AUDIO CAPTIONS.json3 --out poc/out/qday_whisperx
The Hugging Face token is read from HF_TOKEN or the project's .env, and never printed.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from transcribe_compare import (  # noqa: E402
    SENTENCE_WORDS, WINDOW_S, caption_words, lands_ok, norm, pick_sentences, summarize,
)

SR = 16_000
JENSEN_LINES = {128.0: "0:02:08 'some of the time I say something right'", 315.0: "0:05:15 'first event in history'"}


def hf_token() -> str:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env = Path(__file__).resolve().parents[1] / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("HF_TOKEN not set")


def words_of(result: dict, offset: float) -> list[tuple[float, str]]:
    out = []
    for seg in result["segments"]:
        for w in seg.get("words", []):
            if "start" in w and norm(w["word"]):
                out.append((float(offset + w["start"]), norm(w["word"])))  # numpy -> float
    return out


def score_sentence(words, i, w_words, t0, t1) -> dict:
    """Same scoring as transcribe_compare.compare(), on already-transcribed words."""
    sent = words[i:i + SENTENCE_WORDS]
    cap_win = [w for w in words if t0 <= w[0] <= t1]
    offset = cap_win.index(sent[0])
    sm = difflib.SequenceMatcher(None, [w for _, w in cap_win], [w for _, w in w_words], autojunk=False)
    errors = sorted((a + k - offset, w_words[b + k][0] - cap_win[a + k][0])
                    for a, b, size in sm.get_matching_blocks() for k in range(size)
                    if 0 <= a + k - offset < SENTENCE_WORDS)
    return {
        "caption_start_s": round(sent[0][0], 2),
        "caption_text": " ".join(w for _, w in sent),
        "whisper_text": " ".join(w for t, w in w_words if sent[0][0] - 1 <= t <= sent[-1][0] + 1),
        "matched_words": len(errors),
        "start_error_s": round(errors[0][1], 3) if errors else None,
        "start_error_word_index": errors[0][0] if errors else None,
        "median_abs_error_s": round(statistics.median(abs(e) for _, e in errors), 3) if errors else None,
        "max_abs_error_s": round(max(abs(e) for _, e in errors), 3) if errors else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path)
    ap.add_argument("captions", type=Path)
    ap.add_argument("--model", default="medium")
    ap.add_argument("--minutes", type=float, default=10.0, help="length of the speaker/speed test")
    ap.add_argument("--out", type=Path, default=Path("poc/out/whisperx"))
    args = ap.parse_args()

    import torch
    import whisperx
    from whisperx.diarize import DiarizationPipeline

    aux_device = "mps" if torch.backends.mps.is_available() else "cpu"
    audio = whisperx.load_audio(str(args.audio))
    asr = whisperx.load_model(args.model, "cpu", compute_type="int8", language="en")
    align_model, align_meta = whisperx.load_align_model("en", "cpu")

    # ---- Part 1: timing on the 10 sentences ----
    words = caption_words(args.captions)
    rows = []
    for i in pick_sentences(words, 10):
        t0 = max(0.0, words[i][0] - WINDOW_S)
        t1 = t0 + 2 * WINDOW_S
        clip = audio[int(t0 * SR):int(t1 * SR)]
        res = asr.transcribe(clip, batch_size=8, language="en")
        res = whisperx.align(res["segments"], align_model, align_meta, clip, "cpu", return_char_alignments=False)
        row = score_sentence(words, i, words_of(res, t0), t0, t1)
        row["lands_ok"] = bool(row["start_error_s"] is not None and lands_ok(row["start_error_s"]))
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    timing = summarize(rows, f"whisperx-{args.model}")
    print(json.dumps(timing), flush=True)

    # ---- Part 2: speakers and speed on the first N minutes ----
    n = int(args.minutes * 60 * SR)
    part = audio[:n]
    clock = {}
    t = time.perf_counter()
    res = asr.transcribe(part, batch_size=8, language="en")
    clock["transcribe_s"] = time.perf_counter() - t
    t = time.perf_counter()
    res = whisperx.align(res["segments"], align_model, align_meta, part, "cpu", return_char_alignments=False)
    clock["align_s"] = time.perf_counter() - t
    t = time.perf_counter()
    try:
        diarizer = DiarizationPipeline(token=hf_token(), device=aux_device)
        turns = diarizer(part)
    except Exception as e:  # noqa: BLE001 - MPS gaps in pyannote: fall back to CPU
        print(f"diarization on {aux_device} failed ({type(e).__name__}); retrying on cpu", flush=True)
        aux_device = "cpu"
        diarizer = DiarizationPipeline(token=hf_token(), device="cpu")
        turns = diarizer(part)
    clock["diarize_s"] = time.perf_counter() - t
    res = whisperx.assign_word_speakers(turns, res)

    audio_s = n / SR
    speed = {k: round(v, 1) for k, v in clock.items()} | {
        "audio_s": audio_s, "diarize_device": aux_device,
        "realtime_factor": round(sum(clock.values()) / audio_s, 3),
        "est_minutes_for_90min_event": round(sum(clock.values()) / audio_s * 90, 1),
    }
    segs = [{"start": round(float(s["start"]), 1), "end": round(float(s["end"]), 1), "speaker": s.get("speaker"),
             "text": s["text"].strip()} for s in res["segments"]]
    speakers = sorted({s["speaker"] for s in segs if s["speaker"]})
    talk = {sp: round(sum(s["end"] - s["start"] for s in segs if s["speaker"] == sp), 1) for sp in speakers}
    jensen = {label: next((s["speaker"] for s in segs if s["start"] <= at <= s["end"] + 1), None)
              for at, label in JENSEN_LINES.items() if at * SR < n}
    print(json.dumps({"speed": speed, "speakers": talk, "known_jensen_lines": jensen}), flush=True)
    for s in segs:
        print(f"[{s['start']:7.1f}] {s['speaker']}: {s['text'][:90]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(
        {"timing": {"summary": timing, "rows": rows},
         "speakers": {"speed": speed, "talk_time_s": talk, "known_jensen_lines": jensen, "segments": segs}},
        indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
