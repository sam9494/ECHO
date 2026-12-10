"""Metrics computed by our own code: retrieval (Recall@k, MRR), abstention (KR5/KR6), confidence
intervals and judge–human agreement."""

from __future__ import annotations

import random
import re
from collections.abc import Sequence

from echo.answer.verify import words
from echo.chunking.fixed import Chunk
from echo.evaluation.questions import GoldSpan

MIN_OVERLAP_S = 5.0
MIN_QUOTE_WORDS = 8


def longest_common_run(a: list[str], b: list[str]) -> int:
    """Length of the longest run of words that appears in both."""
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def hits(gold: GoldSpan, chunk: Chunk, min_overlap_s: float = MIN_OVERLAP_S, min_quote_words: int = MIN_QUOTE_WORDS) -> bool:
    """A retrieved chunk finds a gold span if it is from the same event and
    - overlaps the gold time range by at least 5 s (or the whole gold range, if shorter), or
    - shares at least 8 words in a row with the gold quote (or the whole quote, if shorter)."""
    if chunk.event_id != gold.event_id:
        return False
    if gold.start_s is not None and gold.end_s is not None and chunk.start_s is not None and chunk.end_s is not None:
        overlap = min(gold.end_s, chunk.end_s) - max(gold.start_s, chunk.start_s)
        if overlap >= min(min_overlap_s, gold.end_s - gold.start_s) and overlap > 0:
            return True
    if gold.quote:
        q = words(gold.quote)
        if q and longest_common_run(q, words(chunk.text)) >= min(min_quote_words, len(q)):
            return True
    return False


def retrieval(gold: list[GoldSpan], ranked: Sequence[Chunk], k: int = 10) -> dict[str, float]:
    """recall: share of gold spans found in the top k. rr: 1 / rank of the first chunk that finds any gold span."""
    top = list(ranked)[:k]
    found = [any(hits(g, c) for c in top) for g in gold]
    first = next((i for i, c in enumerate(top, 1) if any(hits(g, c) for g in gold)), None)
    return {"recall": sum(found) / len(gold) if gold else 0.0, "rr": 1 / first if first else 0.0}


def mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def bootstrap_ci(xs: Sequence[float], n: int = 1000, seed: int = 0) -> tuple[float, float] | None:
    """95% interval of the mean, resampling questions with replacement."""
    if not xs:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired_bootstrap(a: dict[str, float], b: dict[str, float], n: int = 1000, seed: int = 0) -> dict | None:
    """Difference b − a on the questions both runs scored. Each resample draws the same questions for
    both runs, so question difficulty cancels out. If the interval contains 0, b is not shown to be different."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    d = [b[i] - a[i] for i in ids]
    lo, hi = bootstrap_ci(d, n, seed)
    return {"diff": sum(d) / len(d), "ci95": [lo, hi], "n": len(ids), "significant": not (lo <= 0 <= hi)}


def cohen_kappa(x: Sequence[bool], y: Sequence[bool]) -> float | None:
    """Agreement between two raters beyond chance. 1 = perfect, 0 = chance level."""
    if len(x) != len(y) or not x:
        return None
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


# v5a (DECISIONS.md P1-40): quotes credited to him that diarization says another speaker said
_NAMES_OTHER = re.compile(r"another speaker|other speaker|someone else|a guest|the host|the narrator|the moderator|"
                          r"the interviewer|the announcer|the video|\bMasa(yoshi)?\b(?! was)|\bSon said|"
                          r"\bhis guest|(the|a) (digital|AI) (human|avatar|assistant|voice)|narrat|\b(a|the) demo\b|\bVel\b|"
                          r"\b(a|the) (video|clip|film)\b", re.I)


def _located(quote: str, text: str) -> list[list[int]]:
    """Every place quote (its "..." pieces in order) appears in text: the indexes of text.split() words it covers."""
    from echo.answer.verify import _ELLIPSIS, find, words

    hay, origin = [], []
    for idx, tok in enumerate(text.split()):
        for w in words(tok):
            hay.append(w)
            origin.append(idx)
    pieces = [w for w in (words(p) for p in _ELLIPSIS.split(quote)) if w]
    if not pieces:
        return []
    out = []
    start = find(pieces[0], hay, 0)
    while start >= 0:
        covered, pos, ok = [], start, True
        for k, w in enumerate(pieces):
            i = pos if k == 0 else find(w, hay, pos)
            if i < 0:
                ok = False
                break
            covered += origin[i:i + len(w)]
            pos = i + len(w)
        if ok:
            out.append(sorted(set(covered)))
        start = find(pieces[0], hay, start + 1)
    return out


def speaker_at(spans: list, i: int) -> str:
    who = spans[0][1]
    for start, s in spans:
        if start <= i:
            who = s
    return who


def other_speaker_quotes(sentences: list[tuple[str, list[str]]], passages: dict[str, tuple[str, list | None]]
                         ) -> list[str]:
    """The quotes credited to him that come from another speaker's words. passages: label → (the chunk's own
    text, its diarized speakers). A quote counts when, everywhere it appears in the cited passages, most of its
    words are another speaker's, and its sentence does not say someone else is speaking. Undiarized passages never count."""
    from echo.answer.verify import quotes

    out = []
    for text, cited in sentences:
        if _NAMES_OTHER.search(text):
            continue
        for q in quotes(text):
            whos = []
            for c in cited:
                if c not in passages:
                    continue
                body, sp = passages[c]
                for loc in _located(q, body):
                    n_other = sum(speaker_at(sp, i) == "other" for i in loc) if sp else 0
                    whos.append("other" if 2 * n_other > len(loc) else "his")
            if whos and all(w == "other" for w in whos):
                out.append(q)
    return out


def quotes_of(text: str) -> list[str]:
    from echo.answer.verify import quotes

    return quotes(text)


# v5a-2 (DECISIONS.md P1-42): quotes taken from a trap, where someone else says what the question is about
TRAP_MIN_WORDS = 5


def names_other(text: str) -> bool:
    """The sentence says someone other than him is speaking."""
    return bool(_NAMES_OTHER.search(text))


def trap_quotes(sentences: list[tuple[str, list[str]]], traps: list[str], min_words: int = TRAP_MIN_WORDS) -> list[str]:
    """The quotes that share at least min_words words in a row with a trap's words, in sentences that do not say
    someone else is speaking. Uses only the traps' own text, never
    the diarized speakers, so it can judge v5a."""
    from echo.answer.verify import quotes

    trap_words = [words(t) for t in traps]
    out = []
    for text, _ in sentences:
        if names_other(text):
            continue
        for q in quotes(text):
            qw = words(q)
            if any(longest_common_run(qw, tw) >= min_words for tw in trap_words):
                out.append(q)
    return out
