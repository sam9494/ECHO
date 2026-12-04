"""YouTube: video metadata and auto-captions (json3, word-level offsets); audio on request."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from echo.adapters.base import AdapterError, store_file
from echo.l0.store import RawStore
from echo.models import Event, RawObject, SourceKind, SourceRef

# Only stable fields: format URLs expire and would make the stored bytes non-reproducible.
METADATA_FIELDS = (
    "id", "title", "channel", "channel_id", "uploader", "upload_date",
    "duration", "webpage_url", "description", "chapters",
)
CAPTION_LANGS = ["en-orig", "en"]
# YouTube media URLs need a JavaScript runtime; yt-dlp defaults to deno only. Node works too.
JS_RUNTIMES = {"deno": {}, "node": {}}


def slim_metadata(info: dict) -> dict:
    return {k: info.get(k) for k in METADATA_FIELDS}


class YouTubeAdapter:
    name = "youtube"
    version = "1"

    def fetch(self, event: Event, ref: SourceRef, store: RawStore) -> list[RawObject]:
        url = str(ref.url)
        out: list[RawObject] = []
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            opts = {
                "quiet": True,
                "no_warnings": True,
                "noprogress": True,
                "js_runtimes": JS_RUNTIMES,
                "skip_download": True,
                "writeautomaticsub": True,
                "writesubtitles": True,
                "subtitleslangs": CAPTION_LANGS,
                "subtitlesformat": "json3",
                "outtmpl": str(tmp / "%(id)s.%(ext)s"),
            }
            try:
                with YoutubeDL(opts) as ydl:
                    info = ydl.sanitize_info(ydl.extract_info(url, download=True))
            except DownloadError as e:
                raise AdapterError(f"yt-dlp could not read {url}: {e}") from e

            duration = info.get("duration")
            meta_path = tmp / "metadata.json"
            meta_path.write_text(json.dumps(slim_metadata(info), ensure_ascii=False, indent=1, sort_keys=True))
            out.append(store_file(store, meta_path, adapter=self, event=event, source_url=url,
                                  kind=SourceKind.METADATA, media_type="application/json"))

            for cap in sorted(tmp.glob("*.json3")):
                out.append(store_file(store, cap, adapter=self, event=event, source_url=url,
                                      kind=SourceKind.CAPTIONS, media_type="application/json+youtube-json3",
                                      duration_s=duration))

            if ref.audio:
                audio_opts = {"quiet": True, "no_warnings": True, "noprogress": True, "js_runtimes": JS_RUNTIMES,
                              "format": "bestaudio[ext=m4a]/bestaudio",
                              "outtmpl": str(tmp / "audio.%(ext)s")}
                try:
                    with YoutubeDL(audio_opts) as ydl:
                        ydl.download([url])
                except DownloadError as e:
                    raise AdapterError(
                        f"audio download failed for {url} ({e}). YouTube needs a JavaScript runtime: install deno or node."
                    ) from e
                for a in tmp.glob("audio.*"):
                    out.append(store_file(store, a, adapter=self, event=event, source_url=url,
                                          kind=SourceKind.AUDIO, media_type=f"audio/{a.suffix.lstrip('.')}",
                                          duration_s=duration))
        return out
