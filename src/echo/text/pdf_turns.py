"""Earnings-call transcript PDFs (FactSet CallStreet layout) → Turns.

Layout, read from the fonts PyMuPDF reports:
- page 1 is a cover; every page has a header above y=70 and a footer below y=725
- section titles are bold 18pt: MANAGEMENT DISCUSSION SECTION, QUESTION AND ANSWER SECTION
- a speaker starts with their name in Franklin Gothic (12–14pt), then a smaller job-title line;
  Q&A turns also carry a large "Q" or "A" at the right margin
- the operator speaks inline: a bold "Operator:" at the start of a body line
- a row of dots ends a turn

Only this layout is parsed. The other vendor's layout (Q3 FY27) has no Jensen Huang turns, so v0 does
not need it; the parser refuses layouts it does not recognise instead of guessing.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

import pymupdf

from echo.text.models import Token, Turn

HEADER_MAX_Y = 70
FOOTER_MIN_Y = 725
SECTIONS = {"MANAGEMENT DISCUSSION SECTION": "prepared", "QUESTION AND ANSWER SECTION": "qa"}


class LayoutError(ValueError):
    pass


@dataclass
class Line:
    page: int
    y: float
    x: float
    size: float
    font: str
    text: str
    spans: list[tuple[str, str]]  # (font, text)


@dataclass
class _Open:
    speaker: str
    section: str
    lines: list[Line] = field(default_factory=list)


def _lines(doc: pymupdf.Document) -> list[Line]:
    out: list[Line] = []
    for pno in range(1, doc.page_count):  # page 1 is the cover
        for block in doc[pno].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [(s["font"], s["text"]) for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                y = line["bbox"][1]
                if y < HEADER_MAX_Y or y > FOOTER_MIN_Y:
                    continue
                first = next(s for s in line["spans"] if s["text"].strip())
                out.append(
                    Line(pno + 1, y, line["bbox"][0], first["size"], first["font"], "".join(t for _, t in spans).strip(), spans)
                )
    out.sort(key=lambda ln: (ln.page, ln.y, ln.x))
    return out


def _is_body(ln: Line) -> bool:
    return ln.font.startswith(("Arial", "Georgia")) and 9.5 <= ln.size <= 10.5 and ln.x < 100


def _join(lines: list[Line]) -> list[Token]:
    """Body lines → words with page numbers. A line ending in a hyphen joins the next line's first word."""
    toks: list[Token] = []
    carry: tuple[str, int] | None = None
    for ln in lines:
        words = ln.text.split()
        if carry and words:
            words[0] = carry[0] + words[0]
            carry = None
        for i, w in enumerate(words):
            last = i == len(words) - 1
            if last and w.endswith("-") and len(w) > 1 and w[-2].isalnum():
                carry = (w, ln.page)
                continue
            toks.append(Token(text=w, page=ln.page))
    if carry:
        toks.append(Token(text=carry[0], page=carry[1]))
    return toks


def parse(doc: pymupdf.Document, *, source_sha256: str, event_id: str, speaker_of: Callable[[str], str]) -> list[Turn]:
    return parse_lines(_lines(doc), source_sha256=source_sha256, event_id=event_id, speaker_of=speaker_of)


def parse_lines(lines: list[Line], *, source_sha256: str, event_id: str, speaker_of: Callable[[str], str]) -> list[Turn]:
    """Layout rules applied to lines already read from the PDF (and already stripped of headers and footers)."""
    if not any(ln.text in SECTIONS for ln in lines):
        raise LayoutError(f"{event_id}: not the FactSet CallStreet layout (no section titles found)")

    turns: list[Turn] = []
    section: str | None = None
    cur: _Open | None = None
    skip_title = False

    def close() -> None:
        nonlocal cur
        if cur and cur.lines:
            toks = _join(cur.lines)
            if toks:
                turns.append(
                    Turn(
                        source_sha256=source_sha256,
                        event_id=event_id,
                        index=len(turns),
                        speaker_id=cur.speaker,
                        speaker_status="labeled",
                        section=cur.section,
                        tokens=toks,
                    )
                )
        cur = None

    for ln in lines:
        if ln.text in SECTIONS and ln.font.endswith("Bold") and ln.size > 15:
            close()
            section = SECTIONS[ln.text]
            continue
        if section is None:
            continue  # participants list
        if ln.font.startswith("Times") and set(ln.text) <= {"."}:
            close()
            continue
        if ln.font.startswith("Franklin"):
            if ln.size >= 11.5 and ln.x < 100:
                close()
                cur = _Open(speaker_of(ln.text), section)
                skip_title = True
            elif skip_title:
                skip_title = False  # the job-title line under a name
            continue
        if ln.size > 20 and ln.text in {"Q", "A"}:
            continue
        if not _is_body(ln):
            continue
        skip_title = False
        if ln.spans[0][0].startswith("Georgia") and ln.text.startswith("Operator:"):
            close()
            cur = _Open("operator", section)
            body = ln.text[len("Operator:"):].strip()
            if body:
                cur.lines.append(Line(ln.page, ln.y, ln.x, ln.size, ln.font, body, ln.spans))
            continue
        if cur is None:
            cur = _Open("unknown", section)
        cur.lines.append(ln)
    close()
    return turns


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
