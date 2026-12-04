"""PDF documents (earnings call transcripts, CFO commentary). Phase 0 downloads only; no parsing."""

from __future__ import annotations

import tempfile
from pathlib import Path

import httpx

from echo.adapters.base import BROWSER_UA, AdapterError, store_file
from echo.l0.store import RawStore
from echo.models import Event, RawObject, SourceKind, SourceRef


def looks_like_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


class PDFAdapter:
    name = "pdf"
    version = "1"

    def __init__(self, client: httpx.Client | None = None) -> None:
        self.client = client or httpx.Client(headers={"User-Agent": BROWSER_UA}, follow_redirects=True, timeout=60)

    def fetch(self, event: Event, ref: SourceRef, store: RawStore) -> list[RawObject]:
        url = str(ref.url)
        try:
            r = self.client.get(url)
        except httpx.HTTPError as e:
            raise AdapterError(f"network error for {url}: {e}") from e
        if r.status_code != 200:
            raise AdapterError(f"HTTP {r.status_code} for {url}")
        if not looks_like_pdf(r.content):
            raise AdapterError(f"{url} did not return a PDF (content-type {r.headers.get('content-type')})")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "doc.pdf"
            path.write_bytes(r.content)
            return [store_file(store, path, adapter=self, event=event, source_url=url,
                               kind=SourceKind.PDF, media_type="application/pdf")]
