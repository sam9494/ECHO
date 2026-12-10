"""v5a (DECISIONS.md P1-40): which words of a keynote are Jensen Huang's, from diarization and a voiceprint.

pyannote gives anonymous speakers (SPEAKER_00, ...) per recording, each with a voice embedding. His voiceprint is
the mean of each recording's longest-talking speaker; a speaker whose embedding is close enough to it is him.
Each caption word then takes the speaker of the turn it falls in. Chunk text and ids are not changed: a chunk only
gets the list of points where the speaker changes.
"""

from __future__ import annotations

import math

from pydantic import BaseModel

from echo.text.models import Token

JENSEN = "jensen-huang"
OTHER = "other"


class Voice(BaseModel):
    event_id: str
    cluster: str  # SPEAKER_01
    talk_s: float
    similarity: float  # cosine with his voiceprint
    is_jensen: bool
    unsure: bool = False  # v5b (P1-48): close to the threshold; the event is left out and reported


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(_unit(a), _unit(b)))


def talk_time(doc: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in doc["turns"]:
        out[t["speaker"]] = out.get(t["speaker"], 0.0) + t["end"] - t["start"]
    return out


def voiceprint(docs: dict[str, dict]) -> list[float]:
    """The mean (of unit vectors) of each recording's longest-talking speaker."""
    picks = []
    for doc in docs.values():
        talk = talk_time(doc)
        top = max(talk, key=lambda s: (talk[s], s))
        if top in doc["embeddings"]:
            picks.append(_unit(doc["embeddings"][top]))
    if not picks:
        raise ValueError("no recording has speaker embeddings")
    return _unit([sum(xs) / len(picks) for xs in zip(*picks)])


UNSURE = (0.4, 0.6)  # v5b (P1-48): keynotes had nothing between 0.53 (a synthetic voice of him) and 0.83


def classify(docs: dict[str, dict], threshold: float, print_: list[float] | None = None,
             unsure: tuple[float, float] = UNSURE) -> list[Voice]:
    """Every speaker of every recording, with its similarity to his voiceprint. Speakers without an embedding
    (pyannote gives none to very short ones) are not him. unsure: a similarity in [low, high) is flagged.
    print_: his voiceprint; v5b passes the keynotes' one, because in a conversation the longest speaker may
    be the other person."""
    vp = print_ or voiceprint(docs)
    out = []
    for ev, doc in sorted(docs.items()):
        for spk, secs in sorted(talk_time(doc).items()):
            emb = doc["embeddings"].get(spk)
            sim = cosine(emb, vp) if emb else -1.0
            out.append(Voice(event_id=ev, cluster=spk, talk_s=round(secs, 1), similarity=round(sim, 4),
                             is_jensen=sim >= threshold, unsure=unsure[0] <= sim < unsure[1]))
    return out


def word_speakers(tokens: list[Token], turns: list[dict], jensen: set[str]) -> list[str]:
    """JENSEN or OTHER for each word. A word takes the turn its midpoint falls in; when turns overlap, the one
    that started last (who just began talking). A word in a gap, or without a time, keeps the previous word's
    speaker; words before the first turn take the first turn's."""
    ts = sorted(turns, key=lambda t: (t["start"], t["end"]))
    labels: list[str] = []
    prev = (JENSEN if ts[0]["speaker"] in jensen else OTHER) if ts else JENSEN
    i = 0  # turns before ts[i] end before the current word (words are in time order)
    for tok in tokens:
        if tok.t_s is None:
            labels.append(prev)
            continue
        mid = tok.t_s if tok.t_end_s is None else (tok.t_s + tok.t_end_s) / 2
        while i < len(ts) and ts[i]["end"] < mid:  # stops at the first turn still open; later ones are scanned
            i += 1
        hit = None
        for t in ts[i:]:
            if t["start"] > mid:
                break
            if t["end"] >= mid:
                hit = t  # the last one that contains mid: started latest
        if hit is not None:
            prev = JENSEN if hit["speaker"] in jensen else OTHER
        labels.append(prev)
    return labels


def spans(labels: list[str]) -> list[tuple[int, str]]:
    """[(0, JENSEN), (57, OTHER)]: the word index where each speaker starts."""
    out: list[tuple[int, str]] = []
    for i, lab in enumerate(labels):
        if not out or out[-1][1] != lab:
            out.append((i, lab))
    return out


def status(sp: list[tuple[int, str]] | None) -> str | None:
    """'jensen' (all his), 'other' (none of his), 'mixed', or None (not diarized)."""
    if not sp:
        return None
    who = {s for _, s in sp}
    return "mixed" if len(who) > 1 else ("jensen" if who == {JENSEN} else "other")


def runs(tokens: list[Token], labels: list[str], who: str = OTHER) -> list[tuple[int, int]]:
    """[start, end) word ranges where `who` speaks without a break."""
    out, start = [], None
    for i, lab in enumerate(labels + [None]):
        if lab == who and start is None:
            start = i
        elif lab != who and start is not None:
            out.append((start, i))
            start = None
    return out


def share_in(tokens: list[Token], labels: list[str], start_s: float, end_s: float, who: str = JENSEN) -> float | None:
    """The share of words between start_s and end_s labelled `who`; None if no word falls there."""
    inside = [lab for t, lab in zip(tokens, labels) if t.t_s is not None and start_s <= t.t_s <= end_s]
    return sum(lab == who for lab in inside) / len(inside) if inside else None


def usable(voices: list[Voice], events: set[str]) -> tuple[set[str], dict[str, str]]:
    """v5b (P1-48): of these events, the ones to keep (him found, no speaker unsure), and why each other one is
    left out."""
    keep, why = set(), {}
    for ev in sorted(events):
        vs = [v for v in voices if v.event_id == ev]
        if not vs:
            why[ev] = "not diarized"
        elif any(v.unsure for v in vs):
            why[ev] = "unsure: " + ", ".join(f"{v.cluster} {v.similarity:.2f}" for v in vs if v.unsure)
        elif not any(v.is_jensen for v in vs):
            why[ev] = "no speaker matches his voiceprint"
        else:
            keep.add(ev)
    return keep, why
