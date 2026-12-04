"""Load and check the hand-maintained registry (events, aliases, tenures)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import yaml
from pydantic import TypeAdapter

from echo.models import Alias, Event, Tenure

REGISTRY_DIR = Path(__file__).resolve().parents[2] / "registry"


class RegistryError(ValueError):
    pass


def _load(path: Path, model):
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return TypeAdapter(list[model]).validate_python(data)


def load_events(path: Path = REGISTRY_DIR / "events.yaml") -> list[Event]:
    events = _load(path, Event)
    ids = [e.id for e in events]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise RegistryError(f"duplicate event ids: {sorted(dupes)}")
    return events


def load_aliases(path: Path = REGISTRY_DIR / "aliases.yaml") -> list[Alias]:
    aliases = _load(path, Alias)
    owner: dict[str, str] = {}
    for a in aliases:
        key = a.name.casefold()
        if key in owner and owner[key] != a.speaker_id:
            raise RegistryError(f"alias {a.name!r} points to both {owner[key]} and {a.speaker_id}")
        owner[key] = a.speaker_id
    return aliases


def load_tenures(path: Path = REGISTRY_DIR / "tenures.yaml") -> list[Tenure]:
    tenures = _load(path, Tenure)
    groups: dict[tuple[str, str, str], list[Tenure]] = defaultdict(list)
    for t in tenures:
        groups[(t.speaker_id, t.org, t.role)].append(t)
    for key, ts in groups.items():
        ts.sort(key=lambda t: t.start)
        for a, b in zip(ts, ts[1:]):
            if a.end is None or a.end > b.start:
                raise RegistryError(f"overlapping tenures for {key}: {a.start}–{a.end} and {b.start}–{b.end}")
    return tenures


def known_speakers(aliases: list[Alias]) -> set[str]:
    return {a.speaker_id for a in aliases}
