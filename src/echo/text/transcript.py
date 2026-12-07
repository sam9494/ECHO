"""WhisperX transcript JSON (echo.transcribe) → Turns.

Every word keeps its own start and end time from forced alignment. A few words get no time from the
aligner (mostly numbers and symbols it has no characters for); they take the previous word's end, or the
segment's start. A keynote is one Turn and its speaker is assumed, as with captions (DEBT D-008).
"""

from __future__ import annotations

from echo.text.models import Token, Turn


def tokens(doc: dict) -> list[Token]:
    out: list[Token] = []
    last = 0.0
    for seg in doc.get("segments", []):
        seg_start = seg.get("start") if seg.get("start") is not None else last
        for w in seg.get("words", []):
            text = (w.get("word") or "").strip()
            if not text:
                continue
            start = w.get("start")
            start = start if start is not None else max(last, seg_start)
            end = w.get("end")
            end = end if end is not None and end >= start else start
            out.append(Token(text=text, t_s=start, t_end_s=end))
            last = end
    return out


def turns(doc: dict, *, source_sha256: str, event_id: str, speaker_id: str) -> list[Turn]:
    toks = tokens(doc)
    if not toks:
        return []
    return [Turn(source_sha256=source_sha256, event_id=event_id, index=0, speaker_id=speaker_id,
                 speaker_status="assumed", section="keynote", tokens=toks)]
