"""Append-only JSONL manifest of every raw file in L0."""

from __future__ import annotations

from pathlib import Path

from echo.models import RawObject


class Manifest:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def read(self) -> list[RawObject]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [RawObject.model_validate_json(line) for line in f if line.strip()]

    def has(self, obj: RawObject) -> bool:
        key = (obj.sha256, obj.event_id, str(obj.source_url))
        return any((o.sha256, o.event_id, str(o.source_url)) == key for o in self.read())

    def replace_all(self, objs: list[RawObject]) -> None:
        """Rewrite the manifest (metadata only; raw files are never touched). Written atomically."""
        tmp = self.path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for o in objs:
                f.write(o.model_dump_json(exclude_none=True) + "\n")
        tmp.replace(self.path)

    def append(self, obj: RawObject) -> bool:
        """Add one line. Returns False (and writes nothing) if the same file from the same URL is already recorded."""
        if self.has(obj):
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(obj.model_dump_json(exclude_none=True) + "\n")
        return True
