from datetime import date

import pytest
from pydantic import ValidationError

from echo.models import Event, SourceRef, Tenure

REF = SourceRef(adapter="pdf", url="https://example.com/a.pdf", tier="T2")


def test_event_id_must_start_with_date():
    with pytest.raises(ValidationError, match="must start with its date"):
        Event(id="2025-01-08-x", title="x", date=date(2025, 1, 7), kind="keynote", speakers=["a"], sources=[REF])


def test_event_needs_a_speaker_and_a_source():
    with pytest.raises(ValidationError):
        Event(id="2025-01-07-x", title="x", date=date(2025, 1, 7), kind="keynote", speakers=[], sources=[REF])
    with pytest.raises(ValidationError):
        Event(id="2025-01-07-x", title="x", date=date(2025, 1, 7), kind="keynote", speakers=["a"], sources=[])


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        SourceRef(adapter="pdf", url="https://example.com/a.pdf", tier="T2", teir="T1")


def test_tenure_end_needs_its_own_source():
    with pytest.raises(ValidationError, match="end_source_url"):
        Tenure(speaker_id="a", org="o", role="r", start=date(2020, 1, 1), end=date(2021, 1, 1),
               source_url="https://example.com")


def test_tenure_cannot_end_before_start():
    with pytest.raises(ValidationError, match="ends before"):
        Tenure(speaker_id="a", org="o", role="r", start=date(2021, 1, 1), end=date(2020, 1, 1),
               source_url="https://example.com", end_source_url="https://example.com")
