"""Data shapes for Phase 0 (L0 raw sources and the hand-maintained registry)."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

Tier = Literal["T1", "T2", "T3", "T4"]
AdapterName = Literal["youtube", "ibm_video", "pdf", "edgar"]
EventKind = Literal["earnings_call", "keynote", "analyst_qa", "panel", "annual_meeting", "conference", "filing"]


class SourceKind(StrEnum):
    AUDIO = "audio"
    VIDEO = "video"
    CAPTIONS = "captions"
    METADATA = "metadata"
    PDF = "pdf"
    FILING = "filing"


class SourceRef(BaseModel):
    """One place an event can be fetched from."""

    model_config = ConfigDict(extra="forbid")

    adapter: AdapterName
    url: HttpUrl
    tier: Tier
    audio: bool = False  # youtube: also fetch the audio track (captions + metadata are always fetched)
    note: str = ""


class Event(BaseModel):
    """A public event, confirmed by a person to include the named speakers."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}-[a-z0-9-]+$")
    title: str
    date: date
    kind: EventKind
    speakers: list[str] = Field(min_length=1)
    sources: list[SourceRef] = Field(min_length=1)
    note: str = ""

    @model_validator(mode="after")
    def _id_starts_with_date(self) -> Event:
        if not self.id.startswith(self.date.isoformat()):
            raise ValueError(f"event id {self.id!r} must start with its date {self.date}")
        return self


class RawObject(BaseModel):
    """One line of data/manifest.jsonl: an immutable raw file in L0."""

    model_config = ConfigDict(extra="forbid")

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    event_id: str
    adapter: str
    adapter_version: str
    kind: SourceKind
    source_url: HttpUrl
    fetched_at: datetime
    size_bytes: int
    media_type: str
    duration_s: float | None = None
    # Where the official player starts within this file, in seconds. IBM Video replays can hide a
    # lead-in (pre-show, silence): file time minus this offset is the time shown on the official
    # replay. None means not measured; such files start where their replay starts.
    player_offset_s: float | None = None

    def replay_time_s(self, file_time_s: float) -> float:
        """Time on the official replay for a time in this file."""
        return file_time_s - (self.player_offset_s or 0.0)


class Alias(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker_id: str
    name: str
    seen_in: HttpUrl


class Tenure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker_id: str
    org: str
    role: str
    start: date
    start_precision: Literal["day", "month", "year"] = "day"
    end: date | None = None
    source_url: HttpUrl
    end_source_url: HttpUrl | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Tenure:
        if self.end is not None and self.end < self.start:
            raise ValueError(f"tenure ends before it starts: {self}")
        if self.end is not None and self.end_source_url is None:
            raise ValueError(f"a tenure with an end date needs end_source_url: {self.speaker_id} {self.role}")
        return self
