"""The shape every source adapter shares."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from echo.l0.store import RawStore
from echo.models import Event, RawObject, SourceKind, SourceRef

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36"
)


class AdapterError(RuntimeError):
    """A source could not be fetched. The message says why, in words a person can act on."""


class Adapter(Protocol):
    name: str
    version: str

    def fetch(self, event: Event, ref: SourceRef, store: RawStore) -> list[RawObject]: ...


def store_file(
    store: RawStore,
    path: Path,
    *,
    adapter: Adapter,
    event: Event,
    source_url: str,
    kind: SourceKind,
    media_type: str,
    duration_s: float | None = None,
) -> RawObject:
    sha, size = store.put_file(path)
    return RawObject(
        sha256=sha,
        event_id=event.id,
        adapter=adapter.name,
        adapter_version=adapter.version,
        kind=kind,
        source_url=source_url,
        fetched_at=datetime.now(UTC),
        size_bytes=size,
        media_type=media_type,
        duration_s=duration_s,
    )
