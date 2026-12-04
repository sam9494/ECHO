"""echoctl — Phase 0 commands: inventory, fetch, verify, status."""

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

app = typer.Typer(no_args_is_help=True, help="ECHO Phase 0: raw source ingestion (L0).")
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
