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
    text: str  # shown to the model, quoted and verified
    start_s: float | None = None
    end_s: float | None = None
    page_start: int | None = None
    page_end: int | None = None
    context: str | None = None  # searched, never shown: e.g. the analyst question an answer replies to (P1-22)
    # v5a (P1-40): [(word index, "jensen-huang" | "other")], the speaker from that word on; None: not diarized
    speakers: list[tuple[int, str]] | None = None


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


def make_chunk(turn: Turn, chunker: str, ordinal: int, start: int, end: int, context: str | None = None) -> Chunk:
    """The chunk of turn.tokens[start:end], with its times or pages."""
    toks = turn.tokens[start:end]
    times = [t for t in toks if t.t_s is not None]
    pages = [t.page for t in toks if t.page is not None]
    return Chunk(
        id=chunk_id(turn.source_sha256, chunker, turn.index, start),
        chunker=chunker,
        source_sha256=turn.source_sha256,
        event_id=turn.event_id,
        turn_index=turn.index,
        ordinal=ordinal,
        speaker_id=turn.speaker_id,
        speaker_status=turn.speaker_status,
        section=turn.section,
        text=" ".join(t.text for t in toks),
        start_s=times[0].t_s if times else None,
        end_s=max(t.t_end_s or t.t_s for t in times) if times else None,
        page_start=min(pages) if pages else None,
        page_end=max(pages) if pages else None,
        context=context,
    )


def chunk_turn(turn: Turn, size: int = 100, overlap: int = 15, label: str = "") -> list[Chunk]:
    """label: appended to the chunker name to tell corpora apart, e.g. "+whisperx" (DECISIONS.md P1-20)."""
    name = f"fixed-{size}-{overlap}{label}"
    return [make_chunk(turn, name, i, a, b) for i, (a, b) in enumerate(windows(len(turn.tokens), size, overlap))]
