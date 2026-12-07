"""Checks done by code, not by a model (O3 KR1, DECISIONS.md P1-10). Any violation hides the answer.

- every citation names a passage that was retrieved for this question
- when an answer is given, every sentence cites at least one passage
- every quoted span appears word for word in one of the passages its sentence cites

Word for word means the same words in the same order. Case, punctuation and curly vs straight quotes
are ignored, because auto captions have no punctuation and models often capitalise a quote's first word.
"..." inside a quote splits it into pieces; each piece must match and the pieces must come in order.
"""

from __future__ import annotations

import re
from typing import Literal, Protocol

from pydantic import BaseModel

_QUOTE = re.compile(r'"([^"]+)"|“([^”]+)”')
_ELLIPSIS = re.compile(r"\.\.\.|…|\[\.\.\.\]")


class Violation(BaseModel):
    kind: Literal["unknown_citation", "no_citation", "quote_not_found", "empty_answer"]
    sentence: int
    detail: str


class _Sentence(Protocol):
    text: str
    citations: list[str]


class _Answer(Protocol):
    found: bool
    sentences: list[_Sentence]


def words(text: str) -> list[str]:
    text = text.lower().replace("’", "'").replace("‘", "'")
    # auto captions sometimes split symbols from numbers ("100 %", "$ 5"); spacing is not a change of words
    text = re.sub(r"(\d)\s+%", r"\1%", re.sub(r"\$\s+(\d)", r"$\1", text))
    return [t for t in (w.strip("'.,-") for w in re.findall(r"[\w$%'.,-]+", text)) if t]


def find(needle: list[str], hay: list[str], start: int = 0) -> int:
    """Index where needle starts in hay at or after start, or -1."""
    n = len(needle)
    for i in range(start, len(hay) - n + 1):
        if hay[i : i + n] == needle:
            return i
    return -1


def quote_in(quote: str, passage: str) -> bool:
    hay = words(passage)
    pos = 0
    for piece in _ELLIPSIS.split(quote):
        w = words(piece)
        if not w:
            continue
        i = find(w, hay, pos)
        if i < 0:
            return False
        pos = i + len(w)
    return True


def quotes(text: str) -> list[str]:
    return [a or b for a, b in _QUOTE.findall(text)]


def verify(answer: _Answer, passages: dict[str, str]) -> list[Violation]:
    out: list[Violation] = []
    if answer.found and not answer.sentences:
        out.append(Violation(kind="empty_answer", sentence=-1, detail="found=true but no sentences"))
    for i, s in enumerate(answer.sentences):
        unknown = [c for c in s.citations if c not in passages]
        for c in unknown:
            out.append(Violation(kind="unknown_citation", sentence=i, detail=c))
        if answer.found and not s.citations:
            out.append(Violation(kind="no_citation", sentence=i, detail=s.text[:120]))
        cited = [passages[c] for c in s.citations if c in passages]
        for q in quotes(s.text):
            if not any(quote_in(q, p) for p in cited):
                out.append(Violation(kind="quote_not_found", sentence=i, detail=q[:200]))
    return out
