"""Build the v0 corpus (P1-05): L0 raw files → Turns → chunks.

v0 takes keynotes (captions) and earnings calls (PDF) where Jensen Huang is a confirmed speaker, and
keeps only his turns. Panels, conferences and analyst Q&As come later (v5).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import pymupdf

from echo.chunking.fixed import Chunk, chunk_turn
from echo.l0.manifest import Manifest
from echo.l0.store import RawStore
from echo.models import Event, RawObject, SourceKind
from echo.registry import load_aliases, load_events
from echo.text import captions, pdf_turns
from echo.text.models import Turn

SPEAKER = "jensen-huang"
V0_KINDS = {"keynote", "earnings_call"}


def v0_events(events: list[Event]) -> list[Event]:
    return [e for e in events if e.kind in V0_KINDS and SPEAKER in e.speakers]


def event_url(event: Event, objs: list[RawObject]) -> str:
    pdf = next((o for o in objs if o.kind == SourceKind.PDF), None)
    return str(pdf.source_url) if pdf else str(event.sources[0].url)


TEXT_LABELS = {"captions": "", "whisperx": "+whisperx"}  # keynote text source → chunker name suffix (P1-20)


class MissingTranscripts(RuntimeError):
    pass


def keynote_transcript_turns(event: Event, objs: list[RawObject], data_dir: Path) -> list[Turn]:
    from echo import transcribe
    from echo.text import transcript

    pipe = transcribe.pipeline(transcribe.load_config())
    audio = [o for o in objs if o.kind == SourceKind.AUDIO]
    if not audio:
        raise MissingTranscripts(f"{event.id}: no audio in L0 (echoctl fetch --all --kind audio)")
    path = transcribe.output_path(data_dir, audio[0].sha256, pipe)
    if not path.exists():
        raise MissingTranscripts(f"{event.id}: no {pipe} transcript yet (echoctl worker)")
    doc = json.loads(path.read_text(encoding="utf-8"))
    return transcript.turns(doc, source_sha256=audio[0].sha256, event_id=event.id, speaker_id=SPEAKER)


def turns_for(event: Event, objs: list[RawObject], store: RawStore, speaker_of, text: str = "captions",
              data_dir: Path | None = None) -> list[Turn]:
    if event.kind == "keynote" and text == "whisperx":
        return keynote_transcript_turns(event, objs, data_dir)
    if event.kind == "keynote":
        docs = {
            o.sha256: json.loads(store.path_for(o.sha256).read_text(encoding="utf-8"))
            for o in objs
            if o.kind == SourceKind.CAPTIONS
        }
        sha = captions.pick_track(docs)
        return captions.turns(docs[sha], source_sha256=sha, event_id=event.id, speaker_id=SPEAKER) if sha else []
    out: list[Turn] = []
    for o in objs:
        if o.kind == SourceKind.PDF:
            with pymupdf.open(store.path_for(o.sha256)) as doc:
                out += pdf_turns.parse(doc, source_sha256=o.sha256, event_id=event.id, speaker_of=speaker_of)
    return out


def build(data_dir: Path, size: int = 100, overlap: int = 15,
          text: str = "captions") -> tuple[list[tuple[Event, str]], list[Turn], list[Chunk]]:
    """Returns (events with their URL, all turns, Jensen chunks).
    text: where keynote text comes from: YouTube captions (v0) or WhisperX transcripts (v3). Earnings calls
    always come from their PDFs. The chunker name carries the source, so both corpora can live side by side."""
    if text not in TEXT_LABELS:
        raise ValueError(f"text must be one of {sorted(TEXT_LABELS)}")
    store = RawStore(data_dir)
    objs = Manifest(data_dir / "manifest.jsonl").read()
    names = {a.name.casefold(): a.speaker_id for a in load_aliases()}
    speaker_of = lambda name: names.get(name.casefold(), pdf_turns.slug(name))  # noqa: E731

    events, turns, chunks = [], [], []
    for event in v0_events(load_events()):
        mine = [o for o in objs if o.event_id == event.id]
        events.append((event, event_url(event, mine)))
        ts = turns_for(event, mine, store, speaker_of, text, data_dir)
        turns += ts
        for t in ts:
            if t.speaker_id == SPEAKER:
                chunks += chunk_turn(t, size, overlap, TEXT_LABELS[text])
    return events, turns, chunks


def corpus_version(chunks: Iterable[Chunk]) -> str:
    """A hash of every chunk's id and text: two runs compare cleanly only on the same corpus."""
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda c: c.id):
        h.update(f"{c.id}\t{c.text}\n".encode())
    return h.hexdigest()[:12]


def write(conn, events: list[tuple[Event, str]], chunks: list[Chunk]) -> None:
    """Replace this chunker's chunks. Events are upserted."""
    names = {c.chunker for c in chunks}
    with conn.transaction():
        for e, url in events:
            conn.execute(
                "INSERT INTO events (id, title, date, kind, url) VALUES (%s,%s,%s,%s,%s) "
                "ON CONFLICT (id) DO UPDATE SET title=excluded.title, date=excluded.date, kind=excluded.kind, url=excluded.url",
                (e.id, e.title, e.date, e.kind, url),
            )
        for name in names:
            conn.execute("DELETE FROM chunks WHERE chunker = %s", (name,))
        with conn.cursor().copy(
            "COPY chunks (id, chunker, source_sha256, event_id, turn_index, ordinal, speaker_id, speaker_status,"
            " section, text, start_s, end_s, page_start, page_end) FROM STDIN"
        ) as cp:
            for c in chunks:
                cp.write_row(
                    (c.id, c.chunker, c.source_sha256, c.event_id, c.turn_index, c.ordinal, c.speaker_id,
                     c.speaker_status, c.section, c.text, c.start_s, c.end_s, c.page_start, c.page_end)
                )


def version_in_db(conn, chunker: str) -> str:
    rows = conn.execute("SELECT id, text FROM chunks WHERE chunker = %s ORDER BY id", (chunker,)).fetchall()
    h = hashlib.sha256()
    for cid, text in rows:
        h.update(f"{cid}\t{text}\n".encode())
    return h.hexdigest()[:12]
