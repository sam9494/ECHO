"""The eval set (eval/questions.yaml). Gold answers point at places in the source, not at chunk ids,
so every chunker (A fixed, B structure-aware, C statements) is scored against the same gold
(DECISIONS.md P1-11, decision 1)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

QUESTIONS_FILE = Path(__file__).resolve().parents[3] / "eval" / "questions.yaml"
Kind = Literal["general", "story", "hedged", "unanswerable"]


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
    note: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> Question:
        if self.kind == "unanswerable" and self.gold:
            raise ValueError(f"{self.id}: an unanswerable question has no gold spans")
        if self.kind != "unanswerable" and (not self.gold or not self.reference_answer):
            raise ValueError(f"{self.id}: needs gold spans and a reference answer")
        if self.kind == "hedged" and not self.must_keep:
            raise ValueError(f"{self.id}: a hedged question lists the words to keep")
        return self

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"


def load(path: Path = QUESTIONS_FILE) -> list[Question]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    qs = [Question(**q) for q in data]
    ids = [q.id for q in qs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate question ids")
    return qs


def version(path: Path = QUESTIONS_FILE) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
