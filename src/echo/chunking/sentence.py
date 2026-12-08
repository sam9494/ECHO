"""Chunker A as P1-03 first meant it (DECISIONS.md P1-22): whole sentences up to ~100 words, overlapping by one
sentence. Needs punctuation, so keynotes use the WhisperX transcripts (v3). Never crosses a Turn."""

from __future__ import annotations

import re

from echo.chunking.fixed import Chunk, make_chunk, windows
from echo.text.models import Token, Turn

# a word ends a sentence if it ends in . ? or ! (maybe followed by closing quotes or brackets), unless it is one of
# these abbreviations. A decimal ($0.5) has its point inside the word, so it never ends one. (DEBT D-032)
_END = re.compile(r"[.?!][\"'”’)\]]*$")
ABBREVIATIONS = frozenset({"mr.", "mrs.", "ms.", "dr.", "st.", "jr.", "sr.", "vs.", "etc.", "e.g.", "i.e.", "u.s.",
                           "u.k.", "inc.", "co.", "corp.", "ltd.", "no.", "approx."})


def ends_sentence(word: str) -> bool:
    return bool(_END.search(word)) and word.lower().lstrip("(\"'“‘") not in ABBREVIATIONS


def sentences(tokens: list[Token]) -> list[tuple[int, int]]:
    """[start, end) token range of each sentence; trailing words without an end mark make the last one."""
    out, start = [], 0
    for i, t in enumerate(tokens):
        if ends_sentence(t.text):
            out.append((start, i + 1))
            start = i + 1
    if start < len(tokens):
        out.append((start, len(tokens)))
    return out


def pack(sents: list[tuple[int, int]], size: int = 100, max_overlap: int = 30) -> list[tuple[int, int]]:
    """[start, end) word ranges: as many whole sentences as fit in `size` words. The next range starts with the
    previous range's last sentence if that sentence has at most `max_overlap` words. A sentence longer than `size`
    is cut into fixed windows on its own."""
    if not 0 <= max_overlap < size:
        raise ValueError("need 0 <= max_overlap < size")
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(sents):
        start = sents[i][0]
        j = i
        while j < len(sents) and sents[j][1] - start <= size:
            j += 1
        if j == i:  # one sentence longer than size
            a, b = sents[i]
            out += [(a + x, a + y) for x, y in windows(b - a, size, 0)]
            i += 1
            continue
        out.append((start, sents[j - 1][1]))
        if j == len(sents):
            break
        last = sents[j - 1]
        i = j - 1 if j - 1 > i and last[1] - last[0] <= max_overlap else j
    return out


def chunk_turn(turn: Turn, size: int = 100, max_overlap: int = 30, label: str = "",
               context: str | None = None) -> list[Chunk]:
    """chunker name: sent-{size}{label}, e.g. sent-100+whisperx, sent-100+whisperx+q."""
    name = f"sent-{size}{label}"
    return [make_chunk(turn, name, i, a, b, context)
            for i, (a, b) in enumerate(pack(sentences(turn.tokens), size, max_overlap))]
