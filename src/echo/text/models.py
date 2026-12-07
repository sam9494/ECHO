"""Text with anchors: every word keeps where it came from (a time in a video, a page in a PDF)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

SpeakerStatus = Literal["labeled", "assumed"]  # labeled: the source names the speaker; assumed: we guessed


class Token(BaseModel):
    """One word. Videos: start and end time in seconds. PDFs: page number (1-based)."""

    model_config = ConfigDict(frozen=True)

    text: str
    t_s: float | None = None
    t_end_s: float | None = None
    page: int | None = None


class Turn(BaseModel):
    """What one person said without being interrupted."""

    source_sha256: str
    event_id: str
    index: int  # position of this turn within its source
    speaker_id: str
    speaker_status: SpeakerStatus
    section: str  # where in the event: "prepared", "qa", "keynote"
    tokens: list[Token]

    @property
    def text(self) -> str:
        return " ".join(t.text for t in self.tokens)
