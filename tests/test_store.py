import hashlib
import os
from datetime import UTC, datetime

from echo.l0.manifest import Manifest
from echo.l0.store import RawStore
from echo.models import RawObject


def test_put_is_content_addressed_and_idempotent(tmp_path):
    store = RawStore(tmp_path)
    src = tmp_path / "a.bin"
    src.write_bytes(b"hello")
    sha, size = store.put_file(src)
    assert sha == hashlib.sha256(b"hello").hexdigest() and size == 5
    assert store.path_for(sha).read_bytes() == b"hello"
    assert store.put_bytes(b"hello") == (sha, 5)
    assert len(list((tmp_path / "raw").rglob("*"))) == 2  # one shard dir + one file


def test_stored_files_are_read_only_and_verifiable(tmp_path):
    store = RawStore(tmp_path)
    sha, _ = store.put_bytes(b"data")
    path = store.path_for(sha)
    assert not os.access(path, os.W_OK)
    assert store.verify(sha)
    os.chmod(path, 0o644)
    path.write_bytes(b"tampered")
    assert not store.verify(sha)
    assert not store.verify("0" * 64)


def _obj(sha="a" * 64, url="https://example.com/x"):
    return RawObject(sha256=sha, event_id="2025-01-07-x", adapter="pdf", adapter_version="1", kind="pdf",
                     source_url=url, fetched_at=datetime.now(UTC), size_bytes=1, media_type="application/pdf")


def test_manifest_appends_once_per_file_and_url(tmp_path):
    m = Manifest(tmp_path / "manifest.jsonl")
    assert m.read() == []
    assert m.append(_obj())
    assert not m.append(_obj())  # same bytes, same URL, same event: no second line
    assert m.append(_obj(url="https://example.com/mirror"))
    assert [o.source_url.unicode_string() for o in m.read()] == ["https://example.com/x", "https://example.com/mirror"]
