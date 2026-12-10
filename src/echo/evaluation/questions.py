"""The eval set (eval/questions.yaml). Gold answers point at places in the source, not at chunk ids,
so every chunker (A fixed, B structure-aware, C statements) is scored against the same gold
(DECISIONS.md P1-11, decision 1)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

ROOT = Path(__file__).resolve().parents[3]
QUESTIONS_FILE = ROOT / "eval" / "questions.yaml"
HOLDOUT_FILE = ROOT / "eval" / "holdout.yaml"  # only for confirming a result, never for choosing (DECISIONS P1-37)
Kind = Literal["general", "story", "hedged", "unanswerable", "attribution"]
ATTRIBUTION_FILE = ROOT / "eval" / "attribution.yaml"  # who said it (DECISIONS P1-42)


class GoldSpan(BaseModel):
    """Videos: start_s/end_s on the event's video. PDFs: page and a short quote from that page."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    start_s: float | None = None
    end_s: float | None = None
    page: int | None = None
    quote: str | None = None

    @model_validator(mode="after")
    def _located(self) -> GoldSpan:
        timed = self.start_s is not None and self.end_s is not None
        if not timed and self.quote is None:
            raise ValueError(f"gold span in {self.event_id} needs start_s/end_s or a quote")
        if timed and self.end_s < self.start_s:
            raise ValueError(f"gold span in {self.event_id} ends before it starts")
        return self


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    kind: Kind
    gold: list[GoldSpan] = []
    reference_answer: str | None = None
    must_keep: list[str] = []  # hedged questions: words the answer has to keep
    absent: list[str] = []  # unanswerable questions: words the corpus must not contain (checked by check())
    # attribution questions (P1-42): places where someone else says what the question is about; an answer must
    # not credit those words to him. Without gold, only someone else said it (the right answer: not found, or
    # "another speaker said"); with gold, he said something too.
    trap: list[GoldSpan] = []
    note: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> Question:
        if self.kind == "unanswerable" and self.gold:
            raise ValueError(f"{self.id}: an unanswerable question has no gold spans")
        if self.kind == "attribution" and not self.trap:
            raise ValueError(f"{self.id}: an attribution question marks where someone else said it (trap)")
        if self.trap and self.kind != "attribution":
            raise ValueError(f"{self.id}: only an attribution question has traps")
        if self.kind == "attribution" and bool(self.gold) != bool(self.reference_answer):
            raise ValueError(f"{self.id}: gold spans and a reference answer go together")
        if self.kind not in ("unanswerable", "attribution") and (not self.gold or not self.reference_answer):
            raise ValueError(f"{self.id}: needs gold spans and a reference answer")
        if self.kind == "hedged" and not self.must_keep:
            raise ValueError(f"{self.id}: a hedged question lists the words to keep")
        if self.absent and self.kind != "unanswerable":
            raise ValueError(f"{self.id}: only an unanswerable question lists words the corpus must not contain")
        return self

    @property
    def answerable(self) -> bool:
        """He said something that answers it: every kind but unanswerable, and attribution questions with gold."""
        return bool(self.gold) if self.kind == "attribution" else self.kind != "unanswerable"


def load(path: Path = QUESTIONS_FILE) -> list[Question]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    qs = [Question(**q) for q in data]
    ids = [q.id for q in qs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate question ids")
    return qs


def version(path: Path = QUESTIONS_FILE) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def file_label(path: Path) -> str:
    """How a result file names its question set: relative to the project when it is inside it."""
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


# ---------- checking a question set against the corpus (DECISIONS P1-37) ----------

@dataclass
class Problem:
    question_id: str
    what: str


def _overlaps(a: GoldSpan, b: GoldSpan) -> bool:
    """Same place in the source: overlapping time on one video, or the same page of one PDF."""
    if a.event_id != b.event_id:
        return False
    if a.start_s is not None and b.start_s is not None:
        return min(a.end_s, b.end_s) > max(a.start_s, b.start_s)
    return a.page is not None and a.page == b.page


def check(conn, qs: list[Question], *, chunker: str, against: list[Question] = (), strict: bool = True) -> list[Problem]:
    """What a question set gets wrong, found by code (no person checks the questions, P1-17).
    - Every gold span's quote shares at least 8 words in a row (or the whole quote, if shorter) with a chunk of
      that event, and that chunk lies in the span: overlapping its time range (videos) or on its page (PDFs).
    - An unanswerable question's absent words appear in no chunk (whole words, case ignored).
    - No gold span lies where a gold span of against lies.
    strict: every gold span has a quote and every unanswerable question lists absent words."""
    from echo.answer.verify import words
    from echo.evaluation.metrics import MIN_QUOTE_WORDS, longest_common_run

    out: list[Problem] = []
    for q in qs:
        for role, g in [("gold", g) for g in q.gold] + [("trap", t) for t in q.trap]:
            where = f"{role} {g.event_id} " + (f"{g.start_s:g}-{g.end_s:g} s" if g.start_s is not None else f"p{g.page}")
            if g.quote is None:
                if strict:
                    out.append(Problem(q.id, f"{where} has no quote"))
                continue
            rows = conn.execute("SELECT text, start_s, end_s, page_start, page_end FROM chunks "
                                "WHERE chunker = %s AND event_id = %s", (chunker, g.event_id)).fetchall()
            if not rows:
                out.append(Problem(q.id, f"no chunks of {g.event_id} in {chunker}"))
                continue
            qw = words(g.quote)
            need = min(MIN_QUOTE_WORDS, len(qw))
            found = [r for r in rows if longest_common_run(qw, words(r[0])) >= need]
            if not found:
                out.append(Problem(q.id, f"quote not found in {g.event_id}: {g.quote[:60]}"))
                continue
            inside = [r for r in found
                      if (g.start_s is None or (r[1] is not None and min(g.end_s, r[2]) > max(g.start_s, r[1])))
                      and (g.page is None or (r[3] is not None and r[3] <= g.page <= r[4]))]
            if not inside:
                out.append(Problem(q.id, f"quote found in {g.event_id} but not in {where}"))
        if q.kind == "unanswerable":
            if strict and not q.absent:
                out.append(Problem(q.id, "unanswerable question lists no absent words"))
            for w in q.absent:
                n = conn.execute("SELECT count(*) FROM chunks WHERE chunker = %s AND text ~* %s",
                                 (chunker, r"\m" + re.escape(w).replace(r"\ ", r"\s+") + r"\M")).fetchone()[0]
                if n:
                    out.append(Problem(q.id, f"absent word '{w}' is in {n} chunk(s)"))
        for t in q.trap:
            if any(_overlaps(t, g) for g in q.gold):
                out.append(Problem(q.id, f"trap in {t.event_id} overlaps its own gold"))
        for o in against:
            for g in q.gold:
                if any(_overlaps(g, h) for h in o.gold):
                    out.append(Problem(q.id, f"gold span in {g.event_id} overlaps {o.id}"))
    return out
