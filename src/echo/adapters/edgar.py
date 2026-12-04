"""SEC EDGAR filings. SEC requires a User-Agent with a contact address and at most 10 requests/second."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import httpx

from echo.adapters.base import AdapterError, store_file
from echo.l0.store import RawStore
from echo.models import Event, RawObject, SourceKind, SourceRef

NVIDIA_CIK = 1045810
_MIN_INTERVAL_S = 0.12  # stays under SEC's 10 requests/second


def contact_from_env() -> str:
    contact = os.environ.get("EDGAR_CONTACT", "").strip()
    if not contact:
        raise AdapterError("EDGAR_CONTACT is not set. SEC requires a contact address in the User-Agent (see .env.example).")
    return contact


class EdgarAdapter:
    name = "edgar"
    version = "1"

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client
        self._last = 0.0

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                headers={"User-Agent": f"ECHO research project {contact_from_env()}"},
                follow_redirects=True, timeout=60,
            )
        return self._client

    def _get(self, url: str) -> httpx.Response:
        wait = _MIN_INTERVAL_S - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        try:
            r = self.client.get(url)
        except httpx.HTTPError as e:
            raise AdapterError(f"network error for {url}: {e}") from e
        self._last = time.monotonic()
        if r.status_code != 200:
            raise AdapterError(f"EDGAR returned HTTP {r.status_code} for {url}")
        return r

    def list_filings(self, form: str, cik: int = NVIDIA_CIK) -> list[dict]:
        """Recent filings of one form type: [{'date', 'accession', 'url'}]."""
        data = self._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
        recent = data["filings"]["recent"]
        out = []
        for f, d, acc, doc in zip(recent["form"], recent["filingDate"], recent["accessionNumber"], recent["primaryDocument"]):
            if f == form:
                out.append({"date": d, "accession": acc,
                            "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"})
        return out

    def fetch(self, event: Event, ref: SourceRef, store: RawStore) -> list[RawObject]:
        url = str(ref.url)
        r = self._get(url)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "filing.htm"
            path.write_bytes(r.content)
            return [store_file(store, path, adapter=self, event=event, source_url=url,
                               kind=SourceKind.FILING, media_type=r.headers.get("content-type", "text/html").split(";")[0])]
