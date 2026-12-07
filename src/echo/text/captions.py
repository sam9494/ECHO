"""YouTube json3 captions → Turns.

Two kinds of track (DEBT D-009, D-010):
- auto (speech recognition): every word has its own time (tOffsetMs); usually no punctuation.
- uploaded by the channel: usually punctuated; times only per caption line, so every word in a line
  gets the line's start and end.
A keynote becomes one Turn and its speaker is assumed (DEBT D-008).
"""

from __future__ import annotations

import re

from echo.text.models import Token, Turn

_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_NOISE = re.compile(r"^\[[^\]]*\]$|^_+$|^>>+$")  # [Music], [Applause], ______ separators, >> speaker marks


def is_auto(doc: dict) -> bool:
    return any("tOffsetMs" in s for e in doc.get("events", []) for s in e.get("segs", []))


def _words(text: str) -> list[str]:
    text = _TAG.sub("", text.replace("\xa0", " "))  # uploaded tracks can carry <font color=...> styling
    # keep bracketed noise like "[Music]" as one piece so it can be dropped
    pieces = re.findall(r"\[[^\]]*\]|\S+", text)
    return [p for p in pieces if not _NOISE.match(p)]


def tokens(doc: dict) -> list[Token]:
    events = [e for e in doc.get("events", []) if e.get("segs") and not e.get("aAppend")]
    out: list[Token] = []
    if is_auto(doc):
        timed: list[tuple[float, str]] = []
        for e in events:
            start = e["tStartMs"]
            for seg in e["segs"]:
                for w in _words(seg.get("utf8", "")):
                    timed.append(((start + seg.get("tOffsetMs", 0)) / 1000, w))
        timed.sort(key=lambda x: x[0])
        ends = [t for t, _ in timed[1:]]
        last_end = max((e["tStartMs"] + e.get("dDurationMs", 0)) / 1000 for e in events) if events else 0.0
        ends.append(max(last_end, timed[-1][0]) if timed else 0.0)
        out = [Token(text=w, t_s=t, t_end_s=max(t, end)) for (t, w), end in zip(timed, ends)]
    else:
        for e in events:
            start = e["tStartMs"] / 1000
            end = (e["tStartMs"] + e.get("dDurationMs", 0)) / 1000
            for seg in e["segs"]:
                out.extend(Token(text=w, t_s=start, t_end_s=end) for w in _words(seg.get("utf8", "")))
    return out


def turns(doc: dict, *, source_sha256: str, event_id: str, speaker_id: str) -> list[Turn]:
    toks = tokens(doc)
    if not toks:
        return []
    return [
        Turn(
            source_sha256=source_sha256,
            event_id=event_id,
            index=0,
            speaker_id=speaker_id,
            speaker_status="assumed",
            section="keynote",
            tokens=toks,
        )
    ]


def pick_track(docs: dict[str, dict]) -> str | None:
    """Of several caption tracks (sha256 → json3) for one video, prefer the uploaded one."""
    uploaded = [sha for sha, d in docs.items() if not is_auto(d)]
    auto = [sha for sha, d in docs.items() if is_auto(d)]
    return (uploaded or auto or [None])[0]
