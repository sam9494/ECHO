"""Earnings-call Q&A: which analyst question each answer replies to (DECISIONS.md P1-22).

The operator announces each question ("Your next question comes from X with Y"); the turn right after that is
the question, and every turn up to the operator's next turn answers it (often Colette Kress first, then Jensen).
Turns after "there are no further questions" answer nothing: they are closing remarks.
"""

from __future__ import annotations

import re
from collections import defaultdict

from echo.text.models import Turn

OPERATOR = "operator"
_ANNOUNCES = re.compile(r"\bquestion\b.*\bfrom\b", re.IGNORECASE | re.DOTALL)


def questions(turns: list[Turn]) -> dict[tuple[str, int], str]:
    """(source_sha256, turn index) of each answer → the text of the question it replies to."""
    by_source: dict[str, list[Turn]] = defaultdict(list)
    for t in turns:
        if t.section == "qa":
            by_source[t.source_sha256].append(t)
    out: dict[tuple[str, int], str] = {}
    for sha, ts in by_source.items():
        ts.sort(key=lambda t: t.index)
        asked: Turn | None = None
        for i, t in enumerate(ts):
            if t.speaker_id == OPERATOR:
                nxt = ts[i + 1] if i + 1 < len(ts) else None
                announces = bool(_ANNOUNCES.search(t.text)) and nxt is not None and nxt.speaker_id != OPERATOR
                asked = nxt if announces else None
            elif asked is not None and t is not asked:
                out[(sha, t.index)] = asked.text
    return out
