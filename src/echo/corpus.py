"""Build the v0 corpus (P1-05): L0 raw files → Turns → chunks.

v0 takes keynotes (captions) and earnings calls (PDF) where Jensen Huang is a confirmed speaker, and
keeps only his turns. v5b (P1-48) adds panels and conferences (captions), each only once diarized; analyst
Q&As come later (v5d).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import pymupdf

from echo.chunking import fixed, sentence
from echo.chunking.fixed import Chunk
from echo.l0.manifest import Manifest
from echo.l0.store import RawStore
from echo.models import Event, RawObject, SourceKind
from echo.registry import load_aliases, load_events
from echo.text import captions, pdf_turns, qa
from echo.text.models import Turn

SPEAKER = "jensen-huang"
V0_KINDS = {"keynote", "earnings_call"}
DIARIZED_KINDS = {"panel", "conference"}  # v5b: kept only where diarization found him (P1-48)
KINDS = {"v0": V0_KINDS, "v5b": V0_KINDS | DIARIZED_KINDS}
KIND_LABELS = {"v0": "", "v5b": "+v5b"}  # appended last to the chunker name: fixed-100-15+ctx+v5b
CAPTIONED = {"keynote"} | DIARIZED_KINDS  # events whose text comes from YouTube captions


def v0_events(events: list[Event]) -> list[Event]:
    return events_of(events, "v0")


def events_of(events: list[Event], kinds: str = "v0") -> list[Event]:
    if kinds not in KINDS:
        raise ValueError(f"kinds must be one of {sorted(KINDS)}")
    return [e for e in events if e.kind in KINDS[kinds] and SPEAKER in e.speakers]


def event_url(event: Event, objs: list[RawObject]) -> str:
    pdf = next((o for o in objs if o.kind == SourceKind.PDF), None)
    return str(pdf.source_url) if pdf else str(event.sources[0].url)


TEXT_LABELS = {"captions": "", "whisperx": "+whisperx"}  # keynote text source → chunker name suffix (P1-20)
CHUNKERS = ("fixed", "sentence")  # P1-03 / P1-22
QUESTION_LABEL = "+q"  # answers carry the analyst question as search-only context (P1-22)
CONTEXT_LABEL = "+ctx"  # every chunk carries an LLM-written context, searched but never shown (P1-31)


class MissingContexts(RuntimeError):
    pass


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
    if event.kind in CAPTIONED:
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


def build(data_dir: Path, size: int = 100, overlap: int = 15, text: str = "captions", chunker: str = "fixed",
          qa_question: bool = False, chunk_context: str | None = None, kinds: str = "v0",
          diarized: set[str] | None = None,
          ) -> tuple[list[tuple[Event, str]], list[Turn], list[Chunk]]:
    """Returns (events with their URL, all turns, Jensen chunks).
    text: where keynote text comes from: YouTube captions (v0) or WhisperX transcripts (v3). Earnings calls
    always come from their PDFs.
    chunker: fixed windows of `size` words overlapping by `overlap` (v0), or whole sentences up to `size` words (v4).
    qa_question: earnings-call answers carry the analyst question they reply to, searched but not shown (v4).
    chunk_context: a context prompt version (v7d): every chunk carries the context `echoctl context` wrote for the
    same chunk of the corpus built without it; a missing one raises MissingContexts, never half a corpus.
    kinds: which events: v0 (keynotes, earnings calls) or v5b (also panels and conferences, P1-48).
    diarized: the panels and conferences to keep (diarized, him found, nothing unsure); the others are left out,
    never assumed to be him. Required with kinds="v5b".
    The chunker name carries all of this (fixed-100-15, sent-100+whisperx+q, fixed-100-15+ctx+v5b), so corpora
    live side by side."""
    if kinds not in KINDS:
        raise ValueError(f"kinds must be one of {sorted(KINDS)}")
    if KINDS[kinds] & DIARIZED_KINDS and diarized is None:
        raise ValueError("panels and conferences need the set of diarized events to keep")
    if qa_question and chunk_context:
        raise ValueError("qa_question and chunk_context both set the context: choose one")
    if text not in TEXT_LABELS:
        raise ValueError(f"text must be one of {sorted(TEXT_LABELS)}")
    if chunker not in CHUNKERS:
        raise ValueError(f"chunker must be one of {CHUNKERS}")
    label = (TEXT_LABELS[text] + (QUESTION_LABEL if qa_question else "") + (CONTEXT_LABEL if chunk_context else "")
             + KIND_LABELS[kinds])
    store = RawStore(data_dir)
    objs = Manifest(data_dir / "manifest.jsonl").read()
    names = {a.name.casefold(): a.speaker_id for a in load_aliases()}
    speaker_of = lambda name: names.get(name.casefold(), pdf_turns.slug(name))  # noqa: E731

    events, turns, chunks = [], [], []
    for event in events_of(load_events(), kinds):
        if event.kind in DIARIZED_KINDS and event.id not in diarized:
            continue
        mine = [o for o in objs if o.event_id == event.id]
        events.append((event, event_url(event, mine)))
        ts = turns_for(event, mine, store, speaker_of, text, data_dir)
        turns += ts
        asked = qa.questions(ts) if qa_question else {}
        for t in ts:
            if t.speaker_id != SPEAKER:
                continue
            context = asked.get((t.source_sha256, t.index))
            if chunker == "sentence":
                chunks += sentence.chunk_turn(t, size, label=label, context=context)
            else:
                chunks += [c.model_copy(update={"context": context}) for c in fixed.chunk_turn(t, size, overlap, label)]
    if chunk_context:
        chunks = with_contexts(data_dir, chunks, chunk_context)
    return events, turns, chunks


def with_contexts(data_dir: Path, chunks: list[Chunk], prompt_version: str) -> list[Chunk]:
    from echo.text import context as ctx

    out, missing, cache = [], [], {}
    for c in chunks:
        base = ctx.context_base(c.chunker)
        if (c.source_sha256, base) not in cache:
            cache[(c.source_sha256, base)] = ctx.load(data_dir, c.source_sha256, base, prompt_version)
        got = cache[(c.source_sha256, base)].get(ctx.key(c))
        if got is None:
            missing.append(c.event_id)
        out.append(c.model_copy(update={"context": got}))
    if missing:
        n = len(missing)
        raise MissingContexts(f"{n} chunks have no {prompt_version} context, e.g. in {sorted(set(missing))[:3]}: "
                              "run echoctl context first")
    return out


def corpus_version(chunks: Iterable[Chunk]) -> str:
    """A hash of every chunk's id and text: two runs compare cleanly only on the same corpus."""
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda c: c.id):
        h.update(f"{c.id}\t{c.text}\n".encode() if c.context is None else f"{c.id}\t{c.text}\t{c.context}\n".encode())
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
            " section, text, start_s, end_s, page_start, page_end, context) FROM STDIN"
        ) as cp:
            for c in chunks:
                cp.write_row(
                    (c.id, c.chunker, c.source_sha256, c.event_id, c.turn_index, c.ordinal, c.speaker_id,
                     c.speaker_status, c.section, c.text, c.start_s, c.end_s, c.page_start, c.page_end, c.context)
                )


def version_in_db(conn, chunker: str) -> str:
    rows = conn.execute("SELECT id, text, context FROM chunks WHERE chunker = %s ORDER BY id", (chunker,)).fetchall()
    h = hashlib.sha256()
    for cid, text, context in rows:
        h.update(f"{cid}\t{text}\n".encode() if context is None else f"{cid}\t{text}\t{context}\n".encode())
    return h.hexdigest()[:12]


def keynote_turns(data_dir: Path, text: str = "captions") -> dict[str, list[Turn]]:
    """event id → the turns build() chunks for each keynote, from the same files."""
    return caption_turns(data_dir, text, "v0")


def caption_turns(data_dir: Path, text: str = "captions", kinds: str = "v0") -> dict[str, list[Turn]]:
    """event id → the turns build() chunks for each captioned event (keynotes; with v5b also panels and
    conferences), from the same files."""
    store = RawStore(data_dir)
    objs = Manifest(data_dir / "manifest.jsonl").read()
    out = {}
    for event in events_of(load_events(), kinds):
        if event.kind in CAPTIONED and (text == "captions" or event.kind == "keynote"):
            out[event.id] = turns_for(event, [o for o in objs if o.event_id == event.id], store, None, text, data_dir)
    return out


def chunk_speakers(turns: dict[str, list[Turn]], chunker: str, labels: dict[str, list[list[str]]]
                   ) -> dict[str, tuple[str, list[tuple[int, str]]]]:
    """v5a (P1-40): chunk id → (its text, where its speaker changes), for a fixed-* corpus already in the database.
    labels: event id → one speaker label per word, per turn (text.speakers.word_speakers). Ids are recomputed the
    way build() made them, so text and ids stay exactly as they are."""
    from echo.search.expand import overlap_of
    from echo.text import speakers as S

    size = int(chunker.split("-")[1])
    overlap = overlap_of(chunker)
    out = {}
    for ev, ts in turns.items():
        if ev not in labels:
            continue
        for t, labs in zip(ts, labels[ev]):
            if len(labs) != len(t.tokens):
                raise ValueError(f"{ev} turn {t.index}: {len(labs)} labels for {len(t.tokens)} words")
            for a, b in fixed.windows(len(t.tokens), size, overlap):
                cid = fixed.chunk_id(t.source_sha256, chunker, t.index, a)
                out[cid] = (" ".join(x.text for x in t.tokens[a:b]), S.spans(labs[a:b]))
    return out


def write_speakers(conn, chunker: str, found: dict[str, tuple[str, list[tuple[int, str]]]]) -> tuple[int, int]:
    """Set chunks.speakers for these chunks; nothing else changes. A chunk whose text differs from the one
    recomputed raises: the corpus in the database was built from other files. Returns (updated, not in db)."""
    from psycopg.types.json import Jsonb

    rows = dict(conn.execute("SELECT id, text FROM chunks WHERE chunker = %s AND id = ANY(%s)",
                             (chunker, list(found))).fetchall())
    for cid, text in rows.items():
        if text != found[cid][0]:
            raise ValueError(f"chunk {cid}: text in the database differs from the rebuilt one")
    with conn.transaction():
        for cid in rows:
            conn.execute("UPDATE chunks SET speakers = %s WHERE id = %s", (Jsonb(found[cid][1]), cid))
    return len(rows), len(found) - len(rows)


def diarized_events(data_dir: Path, kinds: str = "v5b", threshold: float = 0.6):
    """v5b (P1-48): (voices, docs, keep, why) for the captioned events of these kinds. His voiceprint comes
    from the keynotes only; a panel or conference is kept when diarized, him found and no speaker unsure,
    and `why` says why each other one is left out. Keynotes are always kept (v5a)."""
    from echo.text import speakers as S
    from echo.transcribe import diarize

    docs = diarize.load(data_dir, kinds=kinds)
    kind_of = {e.id: e.kind for e in load_events()}
    keynote_docs = {k: v for k, v in docs.items() if kind_of.get(k) == "keynote"}
    if not keynote_docs:
        raise ValueError("no diarized keynote: his voiceprint comes from the keynotes (echoctl worker --kind diarize)")
    voices = S.classify(docs, threshold, S.voiceprint(keynote_docs))
    wanted = {e.id for e in events_of(load_events(), kinds) if e.kind in DIARIZED_KINDS}
    keep, why = S.usable(voices, wanted)
    return voices, docs, keep, why
