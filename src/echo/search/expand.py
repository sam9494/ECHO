"""v7g (DECISIONS.md P1-38): widen each found passage with words from its neighbours.

A sentence can fall across two fixed windows; when only one of them is found, the generator sees half of it
(holdout vs04). Retrieval and ranking stay as they are: after the top k are chosen, each passage gets the last
`words` words of the chunk before it and the first `words` of the chunk after it, from the same turn and
chunker. Hit.chunk is not changed, so Recall and MRR are computed exactly as before.
"""

from __future__ import annotations

import re

from echo.search.fts import Hit


def overlap_of(chunker: str) -> int:
    """'fixed-100-15+ctx' -> 15. Other chunkers (sentence) overlap by a varying amount: refused."""
    m = re.match(r"fixed-(\d+)-(\d+)(\+|$)", chunker)
    if not m:
        raise ValueError(f"expanding passages needs a fixed-* chunker, not {chunker!r}")
    return int(m.group(2))


def widen(text: str, prev: str | None, nxt: str | None, overlap: int, words: int) -> tuple[str, int, int]:
    """text with up to `words` new words from each neighbour; how many of prev's words come before the new ones
    (for the start time); how many words were added before. A neighbour whose overlap does not match text
    exactly is left out."""
    w = text.split()
    before: list[str] = []
    skipped = 0
    if prev and overlap and words:
        p = prev.split()
        if p[len(p) - overlap:] == w[:overlap]:
            own = p[:len(p) - overlap]
            skipped = max(0, len(own) - words)
            before = own[skipped:]
    after: list[str] = []
    if nxt and overlap and words:
        n = nxt.split()
        if n[:overlap] == w[len(w) - overlap:]:
            after = n[overlap:overlap + words]
    return " ".join(before + w + after), skipped, len(before)


def start_of(prev_start: float | None, prev_end: float | None, prev_words: int, skipped: int) -> float | None:
    """The time of prev's word number `skipped`, assuming its words are spread evenly. An estimate (DEBT D-043)."""
    if prev_start is None or prev_end is None or prev_words <= 0:
        return None
    return prev_start + (prev_end - prev_start) * skipped / prev_words


_SQL = """
SELECT event_id, turn_index, ordinal, text, start_s, end_s FROM chunks
WHERE chunker = %(chunker)s AND (event_id, turn_index, ordinal) IN (SELECT * FROM unnest(%(e)s::text[], %(t)s::int[], %(o)s::int[]))
"""


def expand(conn, hits: list[Hit], words: int) -> list[Hit]:
    """Each hit with its neighbours' words added (Hit.passage, Hit.passage_start_s); order and count unchanged,
    so the labels p1..pk still name the same chunks. One query for all neighbours."""
    if not hits or words <= 0:
        return hits
    chunker = hits[0].chunk.chunker
    overlap = overlap_of(chunker)
    keys = {(h.chunk.event_id, h.chunk.turn_index, h.chunk.ordinal + d) for h in hits for d in (-1, 1)}
    keys = sorted(k for k in keys if k[2] >= 0)
    rows = conn.execute(_SQL, {"chunker": chunker, "e": [k[0] for k in keys], "t": [k[1] for k in keys],
                               "o": [k[2] for k in keys]}).fetchall()
    near = {(r[0], r[1], r[2]): r for r in rows}
    out = []
    for h in hits:
        c = h.chunk
        prev = near.get((c.event_id, c.turn_index, c.ordinal - 1))
        nxt = near.get((c.event_id, c.turn_index, c.ordinal + 1))
        text, skipped, added = widen(c.text, prev[3] if prev else None, nxt[3] if nxt else None, overlap, words)
        start = c.start_s
        est = start_of(prev[4], prev[5], len(prev[3].split()), skipped) if added else None
        if est is not None:  # PDF pages have no times: keep the chunk's
            start = est
        out.append(h.model_copy(update={"passage": text, "passage_start_s": start}))
    return out
