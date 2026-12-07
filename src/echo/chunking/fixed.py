"""Chunker A (P1-03): fixed-size windows of words with overlap. Never crosses a Turn."""

from __future__ import annotations

import hashlib

from pydantic import BaseModel

from echo.text.models import Turn


class Chunk(BaseModel):
    id: str
    chunker: str
    source_sha256: str
    event_id: str
    turn_index: int
    ordinal: int  # position of the chunk within its turn
    speaker_id: str
    speaker_status: str
    section: str
    text: str
    start_s: float | None = None
    end_s: float | None = None
    page_start: int | None = None
    page_end: int | None = None


def chunk_id(source_sha256: str, chunker: str, turn_index: int, start_token: int) -> str:
    """Same input, same id: rebuilding the index does not change ids that eval results point to."""
    return hashlib.sha256(f"{source_sha256}:{chunker}:{turn_index}:{start_token}".encode()).hexdigest()[:16]


def windows(n: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """[start, end) word ranges covering 0..n. The last window is not allowed to be overlap only."""
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    out: list[tuple[int, int]] = []
    start = 0
    while n > 0:
        end = min(start + size, n)
        out.append((start, end))
        if end == n:
            break
        start = end - overlap
    return out


def chunk_turn(turn: Turn, size: int = 100, overlap: int = 15, label: str = "") -> list[Chunk]:
    """label: appended to the chunker name to tell corpora apart, e.g. "+whisperx" (DECISIONS.md P1-20)."""
    name = f"fixed-{size}-{overlap}{label}"
    out = []
    for i, (a, b) in enumerate(windows(len(turn.tokens), size, overlap)):
        toks = turn.tokens[a:b]
        times = [t for t in toks if t.t_s is not None]
        pages = [t.page for t in toks if t.page is not None]
        out.append(
            Chunk(
                id=chunk_id(turn.source_sha256, name, turn.index, a),
                chunker=name,
                source_sha256=turn.source_sha256,
                event_id=turn.event_id,
                turn_index=turn.index,
                ordinal=i,
                speaker_id=turn.speaker_id,
                speaker_status=turn.speaker_status,
                section=turn.section,
                text=" ".join(t.text for t in toks),
                start_s=times[0].t_s if times else None,
                end_s=max(t.t_end_s or t.t_s for t in times) if times else None,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
            )
        )
    return out
