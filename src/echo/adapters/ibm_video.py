"""IBM Video Streaming replays (used by NVIDIA investor relations for some analyst Q&As).

There is no download API. The official embed player is played in a headless browser; the audio
playlist it requests carries a short-lived token, and its segment URLs contain a `__host__`
placeholder that the player swaps for its CDN host. We do the same swap and fetch the segments
in the same browser session. No login, no CAPTCHA. Audio is kept locally for transcription only.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from echo.adapters.base import BROWSER_UA, AdapterError, store_file
from echo.l0.store import RawStore
from echo.models import Event, RawObject, SourceKind, SourceRef

_RECORDED = re.compile(r"video\.ibm\.com/(?:embed/)?recorded/(\d+)")
# Reads the player's position in the file (video.currentTime) and the time the player shows.
_POSITION_JS = """() => {
  const v = document.querySelector('video');
  const shown = document.querySelector('.videoProgressLength.firstProgressText');
  const length = document.querySelector('.videoLength');
  return {file: v ? v.currentTime : 0, shown: shown ? shown.textContent.trim() : null,
          length: length ? length.textContent.trim() : null};
}"""
_SEGMENT = re.compile(r'https://[^\s"]+')


def recorded_id(url: str) -> str:
    m = _RECORDED.search(url)
    if not m:
        raise AdapterError(f"not an IBM Video recorded URL: {url}")
    return m.group(1)


def parse_clock(text: str) -> int:
    """'01:12:50' or '00:02' -> seconds."""
    secs = 0
    for part in text.strip().split(":"):
        secs = secs * 60 + int(part)
    return secs


def offset_from_position(file_time_s: float, shown: str) -> float:
    """Player start within the file. The shown clock has 1 s resolution, so the result is within about 1 s."""
    return round(max(0.0, file_time_s - parse_clock(shown)), 1)


def read_player_offset(page, timeout_s: int = 40) -> float:
    """After play is pressed: wait until the video has a position, then compare it with the shown clock."""
    for _ in range(timeout_s * 2):
        pos = page.evaluate(_POSITION_JS)
        if pos["file"] > 0 and pos["shown"]:
            return offset_from_position(pos["file"], pos["shown"])
        page.wait_for_timeout(500)
    raise AdapterError("the IBM player never reported a playback position")


def measure_player_offset(url: str) -> float:
    """Open the official player for a recorded URL and measure where it starts within the file."""
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    embed = f"https://video.ibm.com/embed/recorded/{recorded_id(url)}"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_context(user_agent=BROWSER_UA, locale="en-US").new_page()
            page.goto(embed, wait_until="domcontentloaded", timeout=60_000)
            page.wait_for_timeout(4_000)
            page.click("[class*=play]", timeout=8_000)
            offset = read_player_offset(page)
            browser.close()
            return offset
    except PlaywrightError as e:
        raise AdapterError(f"browser error for {url}: {str(e).splitlines()[0]}") from e


def segment_urls(playlist: str, host: str) -> list[str]:
    """Init segment (EXT-X-MAP) plus media segments, in order, with the host placeholder filled in."""
    body = playlist.replace("__host__", host)
    return _SEGMENT.findall(body)


def probe_duration(path: Path) -> float | None:
    if not shutil.which("ffprobe"):
        return None
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


class IBMVideoAdapter:
    name = "ibm_video"
    version = "2"  # 2: records player_offset_s
    retries = 4  # CDN gateway errors (502/503/504) and timeouts are usually transient

    def _segment(self, ctx, page, url: str, label: str) -> bytes:
        from playwright.sync_api import Error as PlaywrightError

        last = ""
        for attempt in range(self.retries):
            try:
                r = ctx.request.get(url, headers={"Referer": "https://video.ibm.com/"}, timeout=60_000)
                if r.ok:
                    return r.body()
                last = f"HTTP {r.status}"
                if r.status not in (408, 429, 500, 502, 503, 504):
                    break
            except PlaywrightError as e:
                last = str(e).splitlines()[0]
            page.wait_for_timeout(2_000 * 2**attempt)
        raise AdapterError(f"{label} failed after retries: {last}")

    def fetch(self, event: Event, ref: SourceRef, store: RawStore) -> list[RawObject]:
        from playwright.sync_api import Error as PlaywrightError

        try:
            return self._fetch(event, ref, store)
        except PlaywrightError as e:
            raise AdapterError(f"browser error for {ref.url}: {str(e).splitlines()[0]}") from e

    def _fetch(self, event: Event, ref: SourceRef, store: RawStore) -> list[RawObject]:
        from playwright.sync_api import sync_playwright

        rid = recorded_id(str(ref.url))
        embed = f"https://video.ibm.com/embed/recorded/{rid}"
        with sync_playwright() as p, tempfile.TemporaryDirectory() as td:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(user_agent=BROWSER_UA, locale="en-US")
            page = ctx.new_page()
            got: dict = {}
            page.on("response", lambda r: "content=audio" in r.url and r.ok and got.setdefault("playlist", r))
            page.on("request", lambda r: re.search(r"/chunk_[^/]*\.m4a", r.url) and got.setdefault("chunk", r.url))
            page.goto(embed, wait_until="domcontentloaded", timeout=60_000)
            page.wait_for_timeout(4_000)
            try:
                page.click("[class*=play]", timeout=8_000)
            except Exception as e:  # noqa: BLE001 - surface as an adapter error
                raise AdapterError(f"could not start the IBM player for {embed}: {e}") from e
            for _ in range(40):
                if "playlist" in got and "chunk" in got:
                    break
                page.wait_for_timeout(1_000)
            if "playlist" not in got or "chunk" not in got:
                raise AdapterError(f"the IBM player did not request an audio playlist for {embed}")
            offset = read_player_offset(page)

            urls = segment_urls(got["playlist"].text(), urlparse(got["chunk"]).netloc)
            out_path = Path(td) / "audio.mp4"
            with open(out_path, "wb") as f:
                for i, u in enumerate(urls):
                    f.write(self._segment(ctx, page, u, f"segment {i}/{len(urls)} of {embed}"))
            browser.close()
            obj = store_file(store, out_path, adapter=self, event=event, source_url=str(ref.url),
                             kind=SourceKind.AUDIO, media_type="audio/mp4", duration_s=probe_duration(out_path))
        return [obj.model_copy(update={"player_offset_s": offset})]
