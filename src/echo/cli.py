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


def _fetch_one(event: Event, store: RawStore, manifest: Manifest, registry: dict[str, Adapter]) -> tuple[int, list[str]]:
    added, errors = 0, []
    for ref in event.sources:
        try:
            for obj in registry[ref.adapter].fetch(event, ref, store):
                added += manifest.append(obj)
        except AdapterError as e:
            errors.append(f"{event.id} [{ref.adapter}] {e}")
    return added, errors


@app.command()
def fetch(
    event_id: list[str] = typer.Option(None, "--event", help="Event id(s); omit with --all."),
    all_events: bool = typer.Option(False, "--all", help="Fetch every event in the registry."),
    skip_existing: bool = typer.Option(True, help="Skip events that already have raw files."),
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
    have = {o.event_id for o in manifest.read()}
    registry = adapters()
    total, all_errors = 0, []
    for e in chosen:
        if skip_existing and e.id in have:
            continue
        added, errors = _fetch_one(e, store, manifest, registry)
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
def build(size: int = 100, overlap: int = 15) -> None:
    """Turn L0 raw files into chunks and load them into PostgreSQL (v0: keynotes + earnings calls, Jensen only)."""
    from echo import corpus, db

    events, turns, chunks = corpus.build(data_dir(), size, overlap)
    with db.connect() as conn:
        db.migrate(conn)
        corpus.write(conn, events, chunks)
    words = sum(len(c.text.split()) for c in chunks)
    typer.echo(f"{len(events)} events, {len(turns)} turns, {len(chunks)} chunks ({words} words incl. overlap), "
               f"corpus {corpus.corpus_version(chunks)}")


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
    with db.connect() as conn, db.connect() as log:
        res = answer(conn, LLM(DbSink(log)), question, model=cfg.generator, prompt_version=cfg.prompt,
                     retrieval=cfg.retrieval(), embedder=embedder, effort=cfg.effort)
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
            typer.echo(f"[{n}] {h.event_title}, {h.event_date}  {_link(h.event_url, h.chunk.start_s, h.chunk.page_start)}{unverified}")
    if show_passages:
        for i, h in enumerate(res.hits, 1):
            typer.echo(f"\n--- p{i} {h.event_title} ({h.chunk.event_id})\n{h.chunk.text}")
    typer.echo(f"\n{res.latency_ms} ms, US${res.cost_usd:.4f}", err=True)


index_app = typer.Typer(no_args_is_help=True, help="Search indexes beyond full-text (v1: chunk vectors).")
app.add_typer(index_app, name="index")


@index_app.command("embed")
def index_embed(embedder: str = "bge-m3", chunker: str = "fixed-100-15") -> None:
    """Compute vectors for chunks that have none yet (needs `uv sync --extra embed`). Safe to run again."""
    from echo import db
    from echo.search import embed

    with db.connect() as conn:
        db.migrate(conn)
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
    config: Path = typer.Option(None, help="Config file to run; default: the current one (config/v1.yaml)."),
) -> None:
    """Run the eval set and write eval/results/<run_id>.json."""
    from echo.evaluation import run as R

    cfg = R.load_config(config or R.CONFIG)
    judges = [cfg.judge, *cfg.other_judges] if all_judges else (judge or None)
    path = R.run(cfg, stage=stage, judges=judges, only=only or None, note=note, use_langfuse=None if langfuse else False)
    res = R.load_result(str(path))
    typer.echo(f"{path.relative_to(PROJECT_DIR)}  cost US${res['total_cost_usd']:.3f}")
    for k, v in res["summary"].items():
        if isinstance(v, dict) and v["n"]:
            ci = f"  [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]" if v["ci95"] else ""
            typer.echo(f"  {k:55s} {v['mean']:.3f}{ci}  n={v['n']}")
        elif not isinstance(v, dict):
            typer.echo(f"  {k:55s} {v}")


@eval_app.command("rejudge")
def eval_rejudge(
    run_id: str,
    judge: list[str] = typer.Option(None, help="Judge model(s); default: the judges of the source run."),
    note: str = "",
) -> None:
    """Judge a run's stored answers again (no retrieval, no generation); labels made on that run still apply."""
    from echo.evaluation import run as R

    path = R.rejudge(run_id, judges=judge or None, note=note)
    res = R.load_result(str(path))
    typer.echo(f"{path.relative_to(PROJECT_DIR)}  answers from {res['answers_from']}  cost US${res['total_cost_usd']:.3f}")
    for k, v in res["summary"].items():
        if "/" in k and k.split("/")[-1] in res["rejudged_metrics"] and v["n"]:
            typer.echo(f"  {k:55s} {v['mean']:.3f}  n={v['n']}")
    errors = [f"{r['id']} {e}" for r in res["questions"] for s in r["judges"].values() for e in s.get("_errors", [])]
    for e in errors:
        typer.echo(f"  error: {e}", err=True)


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
