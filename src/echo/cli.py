"""echoctl — Phase 0 (inventory, fetch, verify, status) and Phase 1 v0 (build, ask, eval)."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import typer
import yaml

from echo.adapters.base import Adapter, AdapterError
from echo.l0.manifest import Manifest
from echo.l0.store import RawStore
from echo.models import Event
from echo.registry import REGISTRY_DIR, known_speakers, load_aliases, load_events, load_tenures

app = typer.Typer(no_args_is_help=True, help="ECHO: raw sources (Phase 0) and cited answers (Phase 1).")
PROJECT_DIR = Path(__file__).resolve().parents[2]


def load_env_file(path: Path) -> None:
    """Read KEY=VALUE lines from a .env file. Variables already set in the environment win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


@app.callback()
def main() -> None:
    load_env_file(PROJECT_DIR / ".env")


def data_dir() -> Path:
    path = Path(os.environ.get("ECHO_DATA_DIR", "data"))
    return path if path.is_absolute() else PROJECT_DIR / path  # relative paths are relative to the project


def adapters() -> dict[str, Adapter]:
    from echo.adapters.edgar import EdgarAdapter
    from echo.adapters.ibm_video import IBMVideoAdapter
    from echo.adapters.pdf import PDFAdapter
    from echo.adapters.youtube import YouTubeAdapter

    return {a.name: a for a in (YouTubeAdapter(), IBMVideoAdapter(), PDFAdapter(), EdgarAdapter())}


@app.command()
def inventory(
    year_from: int = typer.Option(2024, "--from"),
    year_to: int = typer.Option(2026, "--to"),
    out: Path = typer.Option(REGISTRY_DIR / "candidates" / "nvidia_ir.yaml"),
) -> None:
    """List candidate events and transcripts from NVIDIA investor relations (needs human review)."""
    from echo.adapters import nvidia_ir

    years = list(range(year_from, year_to + 1))
    events = nvidia_ir.list_events(years)
    transcripts = nvidia_ir.list_transcripts([y + 1 for y in years])  # NVIDIA's fiscal year runs ahead
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({"events": events, "transcripts": transcripts}, allow_unicode=True, sort_keys=False))
    typer.echo(f"{len(events)} events, {len(transcripts)} transcripts → {out}")


def _fetch_one(event: Event, store: RawStore, manifest: Manifest, registry: dict[str, Adapter],
               kinds: set[str] | None = None) -> tuple[int, list[str]]:
    """kinds: record only raw files of these kinds (the others are still downloaded, but not added to the manifest)."""
    added, errors = 0, []
    for ref in event.sources:
        try:
            for obj in registry[ref.adapter].fetch(event, ref, store):
                if kinds is None or obj.kind.value in kinds:
                    added += manifest.append(obj)
        except AdapterError as e:
            errors.append(f"{event.id} [{ref.adapter}] {e}")
    return added, errors


@app.command()
def fetch(
    event_id: list[str] = typer.Option(None, "--event", help="Event id(s); omit with --all."),
    all_events: bool = typer.Option(False, "--all", help="Fetch every event in the registry."),
    skip_existing: bool = typer.Option(True, help="Skip events that already have raw files."),
    kind: list[str] = typer.Option(None, help="Record only these kinds (e.g. audio), skipping events that already have them. "
                                              "Re-fetched captions are not recorded, so the caption corpus stays put."),
) -> None:
    """Fetch raw sources for events into L0 and record them in the manifest."""
    events = load_events()
    speakers = known_speakers(load_aliases())
    unknown = {s for e in events for s in e.speakers} - speakers
    if unknown:
        raise typer.BadParameter(f"events name speakers with no alias entry: {sorted(unknown)}")
    chosen = events if all_events else [e for e in events if e.id in set(event_id or [])]
    if not chosen:
        raise typer.BadParameter("no events selected (use --event ID or --all)")
    store, manifest = RawStore(data_dir()), Manifest(data_dir() / "manifest.jsonl")
    kinds = set(kind) if kind else None
    have = {o.event_id for o in manifest.read() if kinds is None or o.kind.value in kinds}
    registry = adapters()
    total, all_errors = 0, []
    for e in chosen:
        if skip_existing and e.id in have:
            continue
        if kinds and not (kinds - {"audio"}) and not any(r.audio for r in e.sources):
            continue  # nothing of these kinds to fetch for this event
        added, errors = _fetch_one(e, store, manifest, registry, kinds)
        total += added
        all_errors += errors
        typer.echo(f"{e.id}: +{added} raw files" + (f", {len(errors)} error(s)" if errors else ""))
    for err in all_errors:
        typer.echo(f"ERROR {err}", err=True)
    typer.echo(f"done: {total} new raw files")
    if all_errors:
        raise typer.Exit(1)


@app.command("measure-offsets")
def measure_offsets(remeasure: bool = typer.Option(False, help="Measure again even if already recorded.")) -> None:
    """Record where the official IBM replay player starts within each downloaded IBM file."""
    from echo.adapters.ibm_video import measure_player_offset

    manifest = Manifest(data_dir() / "manifest.jsonl")
    rows = manifest.read()
    changed, errors = 0, []
    for i, o in enumerate(rows):
        if o.adapter != "ibm_video" or (o.player_offset_s is not None and not remeasure):
            continue
        try:
            offset = measure_player_offset(str(o.source_url))
        except AdapterError as e:
            errors.append(f"{o.event_id}: {e}")
            continue
        rows[i] = o.model_copy(update={"player_offset_s": offset})
        changed += 1
        typer.echo(f"{o.event_id}: player starts at {offset:.1f} s of the file")
    if changed:
        manifest.replace_all(rows)
    for err in errors:
        typer.echo(f"ERROR {err}", err=True)
    typer.echo(f"done: {changed} offsets recorded")
    if errors:
        raise typer.Exit(1)


@app.command()
def verify() -> None:
    """Recompute every raw file's sha256 and compare with the manifest."""
    store, rows = RawStore(data_dir()), Manifest(data_dir() / "manifest.jsonl").read()
    missing = [o for o in rows if not store.path_for(o.sha256).exists()]
    bad = [o for o in rows if o not in missing and not store.verify(o.sha256)]
    typer.echo(f"{len(rows)} manifest rows · {len(missing)} missing locally · {len(bad)} hash mismatches")
    for o in missing + bad:
        typer.echo(f"  {o.event_id} {o.kind} {o.sha256[:12]} {o.source_url}", err=True)
    if bad:
        raise typer.Exit(1)


@app.command()
def status() -> None:
    """Phase 0 progress against its key results."""
    events = load_events()
    aliases, tenures = load_aliases(), load_tenures()
    rows = Manifest(data_dir() / "manifest.jsonl").read()
    with_raw = {o.event_id for o in rows}
    typer.echo(f"KR1 events in registry: {len(events)} · with raw files in L0: {len(with_raw & {e.id for e in events})}")
    typer.echo(f"KR2 raw files: {len(rows)} · by kind: {dict(Counter(o.kind.value for o in rows))}")
    typer.echo(f"KR3 aliases: {len(aliases)} · tenures: {len(tenures)}")
    typer.echo(f"    events by kind: {dict(Counter(e.kind for e in events))}")


# ---------------------------------------------------------------- Phase 1 v0: RAG

def _link(url: str, start_s: float | None, page: int | None) -> str:
    if page:
        return f"{url}#page={page}"
    if start_s is not None and "youtube.com/watch" in url:
        return f"{url}&t={int(start_s)}s"
    return url


@app.command()
def speakers(chunker: str = typer.Option("fixed-100-15+ctx", help="The corpus whose chunks get speakers."),
             threshold: float = typer.Option(0.6, help="Cosine with his voiceprint at or above which a speaker is him."),
             write: bool = typer.Option(False, "--write", help="Store chunks.speakers (nothing else changes)."),
             show_other: int = typer.Option(0, help="Print the first N stretches labelled 'other', with their text."),
             only: list[str] = typer.Option(None, help="Event ids; default: every diarized keynote."),
             kinds: str = typer.Option("v0", help="v0: keynotes (v5a); v5b: also panels and conferences, found with "
                                                  "the keynotes' voiceprint (P1-48).")) -> None:
    """v5a (P1-40): who speaks where in the keynotes, from diarization files and his voiceprint. Prints each
    speaker's similarity, the share of gold-answer words labelled his, and optionally the 'other' stretches.
    v5b: panels and conferences too; one left out of the corpus (not diarized, him not found, a speaker unsure)
    gets no speakers."""
    from echo import corpus, db
    from echo.evaluation import questions as Q
    from echo.text import speakers as S

    try:
        voices, docs, keep, why = corpus.diarized_events(data_dir(), kinds, threshold)
    except ValueError as e:
        raise typer.BadParameter(f"{e}: echoctl jobs enqueue-diarization, then echoctl worker --kind diarize") from e
    voices = [v for v in voices if not only or v.event_id in only]
    docs = {k: v for k, v in docs.items() if (not only or k in only) and k not in why}
    typer.echo("event | speaker | talk s | similarity | his")
    for v in voices:
        flag = "yes" if v.is_jensen else ("UNSURE" if v.unsure else "")
        typer.echo(f"{v.event_id} | {v.cluster} | {v.talk_s:.0f} | {v.similarity:+.3f} | {flag}")
    for ev, reason in why.items():
        typer.echo(f"left out {ev}: {reason}")
    text = "whisperx" if "+whisperx" in chunker else "captions"
    turns = {ev: ts for ev, ts in corpus.caption_turns(data_dir(), text, kinds).items() if ev in docs}
    labels = {ev: [S.word_speakers(t.tokens, docs[ev]["turns"], {v.cluster for v in voices if v.event_id == ev and v.is_jensen})
                   for t in ts] for ev, ts in turns.items()}
    for ev, ts in turns.items():
        n = sum(len(t.tokens) for t in ts)
        his = sum(lab == S.JENSEN for labs in labels[ev] for lab in labs)
        typer.echo(f"{ev}: {his}/{n} words his ({his / max(n, 1):.1%})")
    shares = []
    for path in (Q.QUESTIONS_FILE, Q.HOLDOUT_FILE):
        for q in Q.load(path):
            for g in q.gold:
                if g.event_id in turns and g.start_s is not None:
                    sh = [S.share_in(t.tokens, labs, g.start_s, g.end_s) for t, labs in zip(turns[g.event_id], labels[g.event_id])]
                    sh = [x for x in sh if x is not None]
                    if sh:
                        shares.append((q.id, g.event_id, g.start_s, sh[0]))
    if shares:
        typer.echo(f"gold spans: {len(shares)}, mean share of words labelled his {sum(s for *_, s in shares) / len(shares):.3f}")
        for qid, ev, st, x in shares:
            if x < 1.0:
                typer.echo(f"  {qid} {ev} @{st:.0f}s: {x:.2f} his")
    shown = 0
    for ev, ts in turns.items():
        for t, labs in zip(ts, labels[ev]):
            for a, b in S.runs(t.tokens, labs):
                if shown >= show_other:
                    break
                shown += 1
                before = " ".join(x.text for x in t.tokens[max(0, a - 12):a])
                said = " ".join(x.text for x in t.tokens[a:min(b, a + 30)])
                typer.echo(f"\n[{shown}] {ev} @{t.tokens[a].t_s or 0:.0f}s, {b - a} words\n  ...{before} || {said}{' ...' if b - a > 30 else ''}")
    if write:
        found = corpus.chunk_speakers(turns, chunker, labels)
        with db.connect() as conn:
            db.migrate(conn)
            updated, missing = corpus.write_speakers(conn, chunker, found)
        typer.echo(f"chunks.speakers set on {updated} chunks of {chunker} ({missing} recomputed ids not in the db)")


@app.command()
def build(size: int = 100, overlap: int = 15,
          text: str = typer.Option("captions", help="Keynote text: captions (v0) or whisperx (v3 transcripts)."),
          chunker: str = typer.Option("fixed", help="fixed: windows of SIZE words overlapping by OVERLAP (v0); "
                                                    "sentence: whole sentences up to SIZE words (v4)."),
          qa_question: bool = typer.Option(False, "--qa-question", help="Earnings-call answers carry the analyst "
                                                                        "question, searched but not shown (v4)."),
          chunk_context: str = typer.Option(None, help="Every chunk carries the context `echoctl context` wrote with "
                                                       "this prompt version, searched but not shown (v7d)."),
          kinds: str = typer.Option("v0", help="v0: keynotes + earnings calls; v5b: also the diarized panels and "
                                               "conferences (P1-48), named +v5b.")) -> None:
    """Turn L0 raw files into chunks and load them into PostgreSQL (keynotes + earnings calls, Jensen only).
    Each variant gets its own chunker name (fixed-100-15, sent-100+whisperx+q), so all corpora stay."""
    from echo import corpus, db

    try:
        diarized = _usable(kinds)
        events, turns, chunks = corpus.build(data_dir(), size, overlap, text, chunker, qa_question, chunk_context,
                                             kinds, diarized)
    except (corpus.MissingTranscripts, corpus.MissingContexts, ValueError) as e:
        raise typer.BadParameter(str(e)) from e
    with db.connect() as conn:
        db.migrate(conn)
        corpus.write(conn, events, chunks)
    words = sum(len(c.text.split()) for c in chunks)
    if qa_question:
        typer.echo(f"{sum(1 for c in chunks if c.context)} chunks carry an analyst question")
    typer.echo(f"{len(events)} events, {len(turns)} turns, {len(chunks)} chunks ({words} words incl. overlap), "
               f"chunker {chunks[0].chunker if chunks else '-'}, corpus {corpus.corpus_version(chunks)}")


def _usable(kinds: str) -> set[str] | None:
    """The panels and conferences a v5b corpus keeps (P1-48); says why each other one is left out."""
    from echo import corpus

    if kinds == "v0":
        return None
    *_, keep, why = corpus.diarized_events(data_dir(), kinds)
    for ev, reason in why.items():
        typer.echo(f"left out {ev}: {reason}", err=True)
    return keep


@app.command()
def context(prompt: str = typer.Option("context_v1", help="Prompt version (src/echo/answer/prompts)."),
            model: str = "anthropic:claude-haiku-5-5",
            only: list[str] = typer.Option(None, help="Source sha256 prefixes to do; default: all."),
            concurrency: int = 4,
            budget: float = typer.Option(1.0, help="Stop once this many US$ are spent."),
            kinds: str = typer.Option("v0", help="v5b: also the diarized panels and conferences (P1-48).")) -> None:
    """Write a search-only context for every chunk of the v0 corpus (fixed-100-15), one transcript at a time with
    prompt caching (DECISIONS.md P1-31). Saved under data/derived/contexts/; a rerun writes only missing ones."""
    from collections import defaultdict

    from echo import corpus, db
    from echo.llm import LLM, DbSink
    from echo.text import context as ctx

    events, turns, chunks = corpus.build(data_dir(), kinds=kinds, diarized=_usable(kinds))
    by_event = {e.id: e for e, _ in events}
    turns_of, chunks_of = defaultdict(list), defaultdict(list)
    for t in turns:
        turns_of[t.source_sha256].append(t)
    for c in chunks:
        chunks_of[c.source_sha256].append(c)
    shas = sorted(s for s in chunks_of if not only or any(s.startswith(p) for p in only))
    with db.connect() as log:
        db.migrate(log)
        llm = LLM(DbSink(log))
        for sha in shas:
            cs = chunks_of[sha]
            try:
                st = ctx.write_contexts(llm, data_dir(), by_event[cs[0].event_id], turns_of[sha], cs, model=model,
                                        prompt_version=prompt, concurrency=concurrency, budget_usd=budget,
                                        run_id=f"context-{prompt}")
            except (ctx.CacheMiss, ctx.OverBudget) as e:
                typer.echo(f"stopped: {e}  (spent US${llm.spent_usd:.3f})", err=True)
                raise typer.Exit(1) from e
            typer.echo(f"{cs[0].event_id} {sha[:8]}: {st['written']} written, {st['failed']} failed, "
                       f"US${st['cost_usd']:.4f}, cache read {st['cache_read_tokens']} tokens")
    typer.echo(f"total US${llm.spent_usd:.3f}")


@app.command()
def ask(question: str, show_passages: bool = typer.Option(False, "--passages", help="Also print the retrieved passages.")) -> None:
    """Answer a question with cited sources (the current config)."""
    from echo import db
    from echo.answer.generate import answer
    from echo.evaluation.run import load_config
    from echo.llm import LLM, DbSink

    cfg = load_config()
    embedder = None
    if cfg.embedder:
        from echo.search import embed

        embedder = embed.get(cfg.embedder)  # loads the model: a few seconds (DEBT D-023)
    reranker = None
    if cfg.reranker:
        from echo.search import rerank

        reranker = rerank.get(cfg.reranker)
    with db.connect() as conn, db.connect() as log:
        res = answer(conn, LLM(DbSink(log)), question, model=cfg.generator, prompt_version=cfg.prompt,
                     retrieval=cfg.retrieval(), embedder=embedder, effort=cfg.effort, reranker=reranker,
                     speaker_marks=cfg.speaker_marks)
    if res.error:
        typer.echo(f"error: {res.error}", err=True)
        raise typer.Exit(1)
    if not res.shown:
        typer.echo("The answer failed verification and is not shown:")
        for v in res.violations:
            typer.echo(f"  - {v.kind} (sentence {v.sentence}): {v.detail}")
    else:
        used: list[str] = []
        for s in res.answer.sentences:
            used += [c for c in s.citations if c not in used]
            refs = "".join(f"[{used.index(c) + 1}]" for c in s.citations)
            typer.echo(f"{s.text} {refs}".rstrip())
        if used:
            typer.echo("")
        for n, c in enumerate(used, 1):
            h = res.chunk_for(c)
            unverified = "  (speaker not verified)" if h.chunk.speaker_status == "assumed" else ""
            typer.echo(f"[{n}] {h.event_title}, {h.event_date}  {_link(h.event_url, h.shown_start_s, h.chunk.page_start)}{unverified}")
    if show_passages:
        if res.rewrites or res.rewrite_error:
            typer.echo("\nsearched also for: " + ("; ".join(res.rewrites) or f"(rewriting failed: {res.rewrite_error})"))
        for i, h in enumerate(res.hits, 1):
            typer.echo(f"\n--- p{i} {h.event_title} ({h.chunk.event_id})\n{h.shown_text}")
    typer.echo(f"\n{res.latency_ms} ms, US${res.cost_usd:.4f}", err=True)


jobs_app = typer.Typer(no_args_is_help=True, help="The PostgreSQL work queue (v3: transcription).")
app.add_typer(jobs_app, name="jobs")


@jobs_app.command("enqueue-transcripts")
def jobs_enqueue_transcripts() -> None:
    """Queue one WhisperX job per keynote recording in L0. Work already queued or done is not queued again."""
    from echo import db, transcribe

    cfg = transcribe.load_config()
    with db.connect() as conn:
        db.migrate(conn)
        added, total = transcribe.enqueue_keynotes(conn, data_dir(), cfg)
    typer.echo(f"{added} queued ({total} keynote recordings in L0), pipeline {transcribe.pipeline(cfg)}")


@jobs_app.command("enqueue-diarization")
def jobs_enqueue_diarization(only: list[str] = typer.Option(None, help="Event ids to queue; default: every keynote."),
                             kinds: str = typer.Option("v0", help="v0: keynotes (v5a); v5b: also panels and conferences.")
                             ) -> None:
    """Queue one speaker-diarization job per recording (v5a keynotes; v5b panels and conferences too). Work already
    queued or done is not queued again."""
    from echo import db
    from echo.transcribe import diarize

    cfg = diarize.load_config()
    with db.connect() as conn:
        db.migrate(conn)
        added, total = diarize.enqueue_keynotes(conn, data_dir(), cfg, only, kinds)
    typer.echo(f"{added} queued ({total} recordings), pipeline {diarize.pipeline(cfg)}")


@jobs_app.command("status")
def jobs_status() -> None:
    """Jobs by kind and status, and the last error of jobs that have one."""
    from echo import db, jobs

    with db.connect() as conn:
        for kind, counts in jobs.status(conn).items():
            typer.echo(f"{kind}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        for key, st, attempts, err in jobs.errors(conn):
            typer.echo(f"  {st} after {attempts} tries: {key}\n    {err.splitlines()[-1] if err else ''}")


@jobs_app.command("retry-failed")
def jobs_retry_failed(kind: str = "transcribe") -> None:
    """Give failed jobs a fresh set of attempts."""
    from echo import db, jobs

    with db.connect() as conn:
        typer.echo(f"{jobs.retry_failed(conn, kind)} requeued")


@app.command()
def worker(kind: str = "transcribe", max_jobs: int = typer.Option(0, help="Stop after this many jobs (0: until the queue is empty)."),
           stale_hours: float = typer.Option(3.0, help="Put back running jobs older than this: their worker died.")) -> None:
    """Take jobs from the queue and run them until it is empty. Safe to stop and start again."""
    import socket
    import time
    from datetime import timedelta

    from echo import db, jobs, transcribe
    from echo.transcribe import diarize

    kinds = {transcribe.KIND: transcribe, diarize.KIND: diarize}  # v5a: diarize jobs share the queue
    if kind not in kinds:
        raise typer.BadParameter(f"unknown job kind {kind!r}")
    mod = kinds[kind]
    cfg, name = mod.load_config(), f"{socket.gethostname()}:{os.getpid()}"
    done = 0
    with db.connect() as conn:
        n = jobs.requeue_stale(conn, timedelta(hours=stale_hours))
        if n:
            typer.echo(f"requeued {n} stale job(s)")
        while not max_jobs or done < max_jobs:
            job = jobs.claim(conn, [kind], name)
            if job is None:
                break
            t0 = time.monotonic()
            typer.echo(f"[{time.strftime('%H:%M:%S')}] job {job.id} {job.payload['event_id']} (try {job.attempts})")
            try:
                out = mod.do_job(job, data_dir(), cfg)
            except Exception as e:  # recorded on the job; the worker moves on
                typer.echo(f"  failed → {jobs.fail(conn, job, f'{type(e).__name__}: {e}')}: {str(e).splitlines()[-1][:200]}", err=True)
            else:
                jobs.complete(conn, job)
                typer.echo(f"  done in {time.monotonic() - t0:.0f} s → {out.name}")
            done += 1
        typer.echo(f"{done} job(s) run; " + ", ".join(f"{k} {v}" for k, v in jobs.status(conn).get(kind, {}).items()))


@app.command("transcribe-sample")
def transcribe_sample(event: str, start: float = 600.0, minutes: float = 10.0,
                      prompt: bool = typer.Option(True, help="Use the vocabulary prompt in config/transcribe.yaml.")) -> None:
    """Transcribe a clip of one keynote (not queued, not used by build): a trial run before the full queue."""
    import time

    from echo import transcribe
    from echo.l0.store import RawStore

    cfg = transcribe.load_config()
    if not prompt:
        cfg = cfg.model_copy(update={"prompt": None})
    sha = dict(transcribe.keynote_audio(data_dir())).get(event)
    if not sha:
        raise typer.BadParameter(f"no audio in L0 for {event}")
    out = data_dir() / "derived" / "samples" / f"{event}.{int(start)}-{int(minutes)}m.{'prompt' if prompt else 'noprompt'}.json"
    t0 = time.monotonic()
    transcribe.run(cfg, RawStore(data_dir()).path_for(sha), out, start=start, duration=minutes * 60)
    typer.echo(f"{out} in {time.monotonic() - t0:.0f} s")


index_app = typer.Typer(no_args_is_help=True, help="Search indexes beyond full-text (v1: chunk vectors).")
app.add_typer(index_app, name="index")


@index_app.command("embed")
def index_embed(embedder: str = "bge-m3", chunker: str = "fixed-100-15",
                copy_from: str = typer.Option(None, help="First copy the vectors of this corpus's identical chunks "
                                                         "(v5b: fixed-100-15+ctx into fixed-100-15+ctx+v5b).")) -> None:
    """Compute vectors for chunks that have none yet (needs `uv sync --extra embed`). Safe to run again."""
    from echo import db
    from echo.search import embed

    with db.connect() as conn:
        db.migrate(conn)
        if copy_from:
            typer.echo(f"copied {embed.copy_vectors(conn, embedder, copy_from, chunker)} vectors from {copy_from}")
        have, total = embed.coverage(conn, embedder, chunker)
        if have == total:
            typer.echo(f"all {total} {chunker} chunks already have {embedder} vectors")
            return
        model = embed.get(embedder)
        n = embed.embed_missing(conn, model, chunker, progress=lambda i, t: typer.echo(f"  {i}/{t}", err=True))
        typer.echo(f"embedded {n} chunks; {embedder} vectors for {chunker}: version {embed.version_in_db(conn, embedder, chunker)}")


eval_app = typer.Typer(no_args_is_help=True, help="Offline evaluation (eval/questions.yaml).")
app.add_typer(eval_app, name="eval")


@eval_app.command("run")
def eval_run(
    stage: str = typer.Option("judge", help="retrieval (free) | answer | judge"),
    judge: list[str] = typer.Option(None, help="Judge model(s); default: the config's main judge."),
    all_judges: bool = typer.Option(False, help="Main judge and other_judges (judge validation)."),
    only: list[str] = typer.Option(None, help="Question ids to run."),
    note: str = "",
    langfuse: bool = typer.Option(True, help="Also record the run as a Langfuse experiment, when Langfuse is set up."),
    config: Path = typer.Option(None, help="Config file to run; default: the current one (config/v5c.yaml)."),
    rewrites_from: str = typer.Option(None, help="Retrieval stage: reuse this run's stored rewrites instead of "
                                                 "rewriting again (compares corpora without rewrite noise)."),
    concurrency: int = typer.Option(6, help="Questions at a time; 1 measures single-user latency."),
    questions: Path = typer.Option(None, help="Question set; default eval/questions.yaml. eval/holdout.yaml only "
                                              "confirms a result (DECISIONS P1-37)."),
) -> None:
    """Run the eval set and write eval/results/<run_id>.json."""
    from echo.evaluation import questions as Q
    from echo.evaluation import run as R

    cfg = R.load_config(config or R.CONFIG)
    judges = [cfg.judge, *cfg.other_judges] if all_judges else (judge or None)
    path = R.run(cfg, stage=stage, judges=judges, only=only or None, note=note, use_langfuse=None if langfuse else False,
                 rewrites_from=rewrites_from, concurrency=concurrency, questions=questions or Q.QUESTIONS_FILE)
    res = R.load_result(str(path))
    typer.echo(f"{path.relative_to(PROJECT_DIR)}  cost US${res['total_cost_usd']:.3f}")
    for k, v in res["summary"].items():
        if isinstance(v, dict) and v["n"]:
            ci = f"  [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]" if v["ci95"] else ""
            typer.echo(f"  {k:55s} {v['mean']:.3f}{ci}  n={v['n']}")
        elif not isinstance(v, dict):
            typer.echo(f"  {k:55s} {v}")


@eval_app.command("check-questions")
def eval_check_questions(
    questions: Path = typer.Option(None, help="Question set to check; default eval/holdout.yaml."),
    against: Path = typer.Option(None, help="Its gold spans must not overlap this set's (e.g. eval/questions.yaml)."),
    chunker: str = typer.Option(None, help="Chunks to look in; default: the current config's."),
    strict: bool = typer.Option(True, help="Every gold span needs a quote, every unanswerable question absent words."),
) -> None:
    """Check a question set against the corpus by code: quotes where the gold says, absent words absent."""
    from echo import db
    from echo.evaluation import questions as Q
    from echo.evaluation import run as R

    qs = Q.load(questions or Q.HOLDOUT_FILE)
    other = Q.load(against) if against else []
    with db.connect() as conn:
        problems = Q.check(conn, qs, chunker=chunker or R.load_config(R.CONFIG).chunker, against=other, strict=strict)
    for p in problems:
        typer.echo(f"  {p.question_id}: {p.what}")
    typer.echo(f"{len(qs)} questions, {len(problems)} problem(s)")
    if problems:
        raise typer.Exit(1)


@eval_app.command("rejudge")
def eval_rejudge(
    run_id: str,
    judge: list[str] = typer.Option(None, help="Judge model(s); default: the judges of the source run."),
    metric: list[str] = typer.Option(None, help="Only these metrics, e.g. citation_support; default: all answer metrics."),
    note: str = "",
) -> None:
    """Judge a run's stored answers again (no retrieval, no generation); labels made on that run still apply."""
    from echo.evaluation import run as R

    path = R.rejudge(run_id, judges=judge or None, metrics=metric or None, note=note)
    res = R.load_result(str(path))
    typer.echo(f"{path.relative_to(PROJECT_DIR)}  answers from {res['answers_from']}  cost US${res['total_cost_usd']:.3f}")
    for k, v in res["summary"].items():
        if "/" in k and k.split("/")[-1] in res["rejudged_metrics"] and v["n"]:
            typer.echo(f"  {k:55s} {v['mean']:.3f}  n={v['n']}")
    errors = [f"{r['id']} {e}" for r in res["questions"] for s in r["judges"].values() for e in s.get("_errors", [])]
    for e in errors:
        typer.echo(f"  error: {e}", err=True)


@eval_app.command("speaker-quotes")
def eval_speaker_quotes(run_id: list[str]) -> None:
    """v5a (P1-40): quotes credited to him that diarization says another speaker said, in stored answers. Reads
    chunks.speakers and each chunk's own text from the database, so runs made before v5a are measured the same way."""
    import json as _json

    from echo import db
    from echo.evaluation import metrics as M

    with db.connect() as conn:
        for rid in run_id:
            raws = [_json.loads(x) for x in (PROJECT_DIR / "eval" / "results" / "raw" / f"{rid}.jsonl").read_text().splitlines() if x]
            ids = list({h["id"] for r in raws for h in r["hits"]})
            chunks = {i: (t, sp) for i, t, sp in conn.execute("SELECT id, text, speakers FROM chunks WHERE id = ANY(%s)", (ids,))}
            hits_n = quotes_n = 0
            bad = []
            for r in raws:
                if not r["answer"] or not r["answer"]["found"]:
                    continue
                passages = {h["label"]: chunks[h["id"]] for h in r["hits"] if h["id"] in chunks}
                sents = [(x["text"], x["citations"]) for x in r["answer"]["sentences"]]
                quotes_n += sum(len(M.quotes_of(t)) for t, _ in sents)
                found = M.other_speaker_quotes(sents, passages)
                hits_n += len(found)
                bad += [(r["id"], q) for q in found]
            typer.echo(f"{rid}: {hits_n} of {quotes_n} quotes are another speaker's words credited to him")
            for qid, q in bad:
                typer.echo(f"  {qid}: \"{q[:120]}\"")


@eval_app.command("compare")
def eval_compare(a: str, b: str) -> None:
    """Compare run b with run a on the same questions (paired bootstrap, 95% interval)."""
    from echo.evaluation import run as R

    c = R.compare(R.load_result(a), R.load_result(b))
    if not c["same_corpus"]:
        typer.echo("note: different corpus versions; only questions both runs scored are compared")
    for m, d in c["metrics"].items():
        if d:
            verdict = "different" if d["significant"] else "no difference shown"
            typer.echo(f"  {m:24s} b−a {d['diff']:+.3f}  [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]  n={d['n']}  {verdict}")


# the questions the user checks before the first full run (DECISIONS P1-11)
QUESTION_CHECK = ["g02", "g11", "g14", "g21", "s02", "s08", "h03", "h06", "u05", "u08"]


@eval_app.command("sync")
def eval_sync() -> None:
    """Make Langfuse match eval/questions.yaml (dataset), and create its score configs and queues."""
    from echo.evaluation import langfuse_sync as LF

    r = LF.sync(LF.client())
    typer.echo(f"dataset {LF.DATASET}: {r.upserted} questions{' (new dataset)' if r.created_dataset else ''}"
               f"{', archived ' + ', '.join(r.archived) if r.archived else ''}")
    if r.new_configs or r.new_queues:
        typer.echo(f"created score configs {r.new_configs}, queues {r.new_queues}")


@eval_app.command("review-questions")
def eval_review_questions(only: list[str] = typer.Option(None, help="Question ids; default: the 10 picked for checking.")) -> None:
    """Put questions in Langfuse's question-check queue, with the transcript at each gold span."""
    from echo.evaluation import langfuse_sync as LF

    lf = LF.client()
    LF.sync(lf)
    n = LF.send_question_check(lf, only or QUESTION_CHECK, PROJECT_DIR / "data")
    typer.echo(f"{n} added to queue {LF.QUESTION_QUEUE} (already there: {len(only or QUESTION_CHECK) - n})")


@eval_app.command("review-judges")
def eval_review_judges(run_id: str, n: int = 30) -> None:
    """Put n answers of a run in Langfuse's judge-validation queue (all hedged ones first, the rest at random)."""
    from echo.evaluation import label
    from echo.evaluation import langfuse_sync as LF
    from echo.evaluation import run as R

    res = R.load_result(run_id)
    ids = label.sample(res, n)
    added = LF.send_judge_review(LF.client(), res, ids)
    typer.echo(f"{added} added to queue {LF.JUDGE_QUEUE}: {', '.join(ids)}")


@eval_app.command("pull-labels")
def eval_pull_labels(what: str = typer.Argument(..., help="questions | <run_id>")) -> None:
    """Copy human labels from Langfuse into eval/labels/*.yaml (the record git keeps)."""
    from echo.evaluation import langfuse_sync as LF
    from echo.evaluation import questions as Q
    from echo.evaluation import run as R

    lf = LF.client()
    if what == "questions":
        labels, name = LF.question_labels(lf), f"question-check-{Q.version()}"
        for qid, lab in labels.items():
            typer.echo(f"  {qid}: {'OK' if lab['ok'] else 'FIX' if lab['ok'] is False else '?'}  {lab['comment']}")
    else:
        labels, name = LF.judge_labels(lf, R.load_result(what)), what
    typer.echo(f"{len(labels)} labelled → {LF.write_labels(name, labels).relative_to(PROJECT_DIR)}")


@eval_app.command("agreement")
def eval_agreement(run_id: str) -> None:
    """Cohen's kappa between eval/labels/<run_id>.yaml and each judge."""
    from echo.evaluation import label

    for judge, a in label.agreement(run_id).items():
        k = a["pooled_kappa"]
        typer.echo(f"{judge}: pooled kappa {k:.2f} (n={a['n']}) {'OK' if k is not None and k >= 0.6 else 'below 0.6: do not use its scores'}")
        for m, v in a["metrics"].items():
            if v["n"]:
                typer.echo(f"   {m:18s} kappa {v['kappa'] if v['kappa'] is None else round(v['kappa'], 2)}  agree {v['agree']}/{v['n']}")
