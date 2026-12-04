import httpx
import pytest

from echo.adapters.base import AdapterError
from echo.adapters.edgar import EdgarAdapter
from echo.adapters.ibm_video import recorded_id, segment_urls
from echo.adapters.nvidia_ir import classify_webcast, parse_event_rows
from echo.adapters.pdf import PDFAdapter
from echo.adapters.youtube import METADATA_FIELDS, slim_metadata
from echo.l0.store import RawStore
from echo.models import SourceRef

from .conftest import FIXTURES


def test_ir_rows_are_cut_at_the_next_date():
    rows = parse_event_rows((FIXTURES / "ir_events_2024.txt").read_text())
    assert rows == [
        {"date": "2024-12-03", "title": "UBS Global Technology and AI Conference"},
        {"date": "2024-11-20", "title": "NVIDIA 3rd Quarter FY25 Financial Results"},
        {"date": "2024-06-26", "title": "NVIDIA 2024 Annual Meeting of Stockholders"},
        {"date": "2024-06-02", "title": "Computex 2024"},
        {"date": "2024-03-19", "title": "GTC Financial Analyst Q&A"},
    ]


def test_webcast_hosts():
    assert classify_webcast("https://video.ibm.com/recorded/1") == "ibm_video"
    assert classify_webcast("https://events.q4inc.com/attendee/1") == "q4"
    assert classify_webcast(None) == "none"


def test_ibm_playlist_host_placeholder_is_filled_in_order():
    urls = segment_urls((FIXTURES / "ibm_audio_playlist.m3u8").read_text(), "cdn.example.net")
    assert urls == [
        "https://cdn.example.net/ums/134164455/rfc/8/init.m4a",
        "https://cdn.example.net/ums/134164455/rfc/8/chunk_1.m4a",
        "https://cdn.example.net/ums/134164455/rfc/8/chunk_2.m4a",
    ]


def test_ibm_recorded_id():
    assert recorded_id("https://video.ibm.com/embed/recorded/134164455") == "134164455"
    with pytest.raises(AdapterError):
        recorded_id("https://video.ibm.com/channel/24737246/video/fg3k48")


def test_youtube_metadata_drops_expiring_fields():
    info = {k: k for k in METADATA_FIELDS} | {"formats": [{"url": "https://expires"}], "requested_subtitles": {}}
    assert set(slim_metadata(info)) == set(METADATA_FIELDS)


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_pdf_adapter_stores_pdf_bytes(tmp_path, event):
    pdf = b"%PDF-1.7\n..."
    adapter = PDFAdapter(_client(lambda req: httpx.Response(200, content=pdf)))
    ref = SourceRef(adapter="pdf", url="https://example.com/t.pdf", tier="T2")
    [obj] = adapter.fetch(event, ref, RawStore(tmp_path))
    assert obj.kind == "pdf" and obj.size_bytes == len(pdf) and obj.event_id == event.id
    assert RawStore(tmp_path).verify(obj.sha256)


@pytest.mark.parametrize("response", [httpx.Response(404), httpx.Response(200, content=b"<html>login</html>")])
def test_pdf_adapter_refuses_non_pdf(tmp_path, event, response):
    adapter = PDFAdapter(_client(lambda req: response))
    with pytest.raises(AdapterError):
        adapter.fetch(event, SourceRef(adapter="pdf", url="https://example.com/t.pdf", tier="T2"), RawStore(tmp_path))


def test_edgar_requires_a_contact(monkeypatch):
    monkeypatch.delenv("EDGAR_CONTACT", raising=False)
    with pytest.raises(AdapterError, match="EDGAR_CONTACT"):
        EdgarAdapter().list_filings("8-K")


def test_edgar_lists_filings_of_one_form():
    recent = {"form": ["8-K", "10-Q", "8-K"], "filingDate": ["2026-11-23", "2026-11-19", "2026-11-12"],
              "accessionNumber": ["0001045810-26-000090", "x", "0001045810-26-000082"],
              "primaryDocument": ["nvda-20261122.htm", "y", "nvda-20261111.htm"]}
    adapter = EdgarAdapter(_client(lambda req: httpx.Response(200, json={"filings": {"recent": recent}})))
    filings = adapter.list_filings("8-K")
    assert [f["url"] for f in filings] == [
        "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000090/nvda-20261122.htm",
        "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000082/nvda-20261111.htm",
    ]


def test_network_errors_become_adapter_errors(tmp_path, event):
    def boom(req):
        raise httpx.ConnectError("certificate verify failed")
    with pytest.raises(AdapterError, match="network error"):
        PDFAdapter(_client(boom)).fetch(event, SourceRef(adapter="pdf", url="https://example.com/t.pdf", tier="T2"),
                                        RawStore(tmp_path))


def test_player_clock_and_offset():
    from echo.adapters.ibm_video import offset_from_position, parse_clock

    assert parse_clock("01:12:50") == 4370 and parse_clock("00:02") == 2
    assert offset_from_position(2493.97, "00:00") == 2494.0  # GTC 2025: player starts 41.6 min into the file
    assert offset_from_position(0.4, "00:00") == 0.4
    assert offset_from_position(1.2, "00:02") == 0.0  # never negative
