import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from datetime import date
from pathlib import Path

import pytest

from echo.models import Event, SourceRef

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def event() -> Event:
    return Event(
        id="2025-01-07-ces-2025-analyst-qa",
        title="CES Financial Analyst Q&A",
        date=date(2025, 1, 7),
        kind="analyst_qa",
        speakers=["jensen-huang"],
        sources=[SourceRef(adapter="ibm_video", url="https://video.ibm.com/recorded/134164455", tier="T1")],
    )
