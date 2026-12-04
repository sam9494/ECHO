"""Phase 0 PoC (KR5): are Whisper word timestamps close enough to jump to a quote?

Compares openai-whisper word start times against YouTube's own caption word times on the same
recording, for 10 sentences. Both are machine timings, so this measures agreement, not truth;
see poc/RESULTS.md for what that means.

KR5 is scored as decided on 2026-12-04: the player starts 1 s before the quote, and a sentence
passes if that does not cut the first word and lands no more than 3 s early.

Run with an interpreter that has openai-whisper installed (it is not a project dependency):
    python3 poc/transcribe_compare.py AUDIO CAPTIONS.json3 --model medium --out poc/out/qday
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

WINDOW_S = 20.0  # audio kept on each side of the sentence
SENTENCE_WORDS = 10
FIXED = [128.0, 315.0]  # the two Quantum Day remarks shown in the prototype (0:02:08, 0:05:15)
# KR5 as decided on 2026-12-04 (option B): the player starts LEAD_S before the transcript time of a quote.
# A sentence passes if that jump point does not cut its first word and lands at most MAX_EARLY_S before it.
LEAD_S = 1.0
MAX_EARLY_S = 3.0


def lands_ok(start_error_s: float) -> bool:
    """start_error_s = transcript time - true time of the first word."""
    jump_vs_word = start_error_s - LEAD_S
    return -MAX_EARLY_S <= jump_vs_word <= 0.0


def summarize(rows: list[dict], model: str) -> dict:
    scored = [r for r in rows if r["start_error_s"] is not None]
    within = [r for r in scored if abs(r["start_error_s"]) <= 1.0]
    lands = [r for r in scored if lands_ok(r["start_error_s"])]
    return {
        "model": model, "sentences": len(rows),
        "within_1s": len(within), "share_within_1s": round(len(within) / len(rows), 3),
        "lead_s": LEAD_S, "max_early_s": MAX_EARLY_S,
        "jump_lands_ok": len(lands), "share_jump_lands_ok": round(len(lands) / len(rows), 3),
        "median_word_error_s": statistics.median(r["median_abs_error_s"] for r in scored),
    }


def norm(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower())


def caption_words(path: Path) -> list[tuple[float, str]]:
    """(start seconds, word) for every word in a YouTube json3 caption file."""
    out = []
    for ev in json.loads(path.read_text())["events"]:
        for seg in ev.get("segs", []):
            w = norm(seg["utf8"])
            if w:
                out.append(((ev["tStartMs"] + seg.get("tOffsetMs", 0)) / 1000, w))
    out.sort()
    return out


def pick_sentences(words: list[tuple[float, str]], n: int) -> list[int]:
    """Indexes of sentence starts: the fixed quotes plus evenly spaced points in the recording."""
    end = words[-1][0]
    targets = FIXED + [end * (i + 1) / (n - len(FIXED) + 1) for i in range(n - len(FIXED))]
    starts = []
    for t in sorted(targets):
        i = min(range(len(words)), key=lambda k: abs(words[k][0] - t))
        starts.append(min(i, len(words) - SENTENCE_WORDS))
    return starts


def cut(audio: Path, start: float, dur: float, dest: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(audio),
                    "-ac", "1", "-ar", "16000", str(dest)], check=True)


def compare(model, audio: Path, words: list[tuple[float, str]], i: int, tmp: Path) -> dict:
    sent = words[i:i + SENTENCE_WORDS]
    t0 = max(0.0, sent[0][0] - WINDOW_S)
    clip = tmp / f"clip_{i}.wav"
    cut(audio, t0, 2 * WINDOW_S, clip)
    res = model.transcribe(str(clip), language="en", fp16=False, word_timestamps=True,
                           condition_on_previous_text=False)
    w_words = [(t0 + w["start"], norm(w["word"])) for s in res["segments"] for w in s.get("words", [])]
    w_words = [w for w in w_words if w[1]]

    # Align the caption words of the whole window to Whisper's words, then read off the sentence.
    cap_win = [w for w in words if t0 <= w[0] <= t0 + 2 * WINDOW_S]
    offset = cap_win.index(sent[0])
    sm = difflib.SequenceMatcher(None, [w for _, w in cap_win], [w for _, w in w_words], autojunk=False)
    errors = []
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            ci = a + k - offset
            if 0 <= ci < SENTENCE_WORDS:
                errors.append((ci, w_words[b + k][0] - cap_win[a + k][0]))
    errors.sort()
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
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("poc/out/compare"))
    ap.add_argument("--rescore", action="store_true", help="recompute the summary of --out without transcribing")
    args = ap.parse_args()

    if args.rescore:
        data = json.loads(args.out.with_suffix(".json").read_text())
        data["summary"] = summarize(data["rows"], data["summary"]["model"])
        args.out.with_suffix(".json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
        print(json.dumps(data["summary"]))
        return

    import whisper

    model = whisper.load_model(args.model, device="cpu")
    words = caption_words(args.captions)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for i in pick_sentences(words, args.n):
            row = compare(model, args.audio, words, i, Path(td))
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
    summary = summarize(rows, args.model)
    print(json.dumps(summary))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
