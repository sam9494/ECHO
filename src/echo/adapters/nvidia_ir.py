"""NVIDIA investor relations site → candidate events and earnings-call transcripts.

This produces *candidates* only. A person confirms who actually spoke before an event
goes into registry/events.yaml; that check is the first gate of speaker attribution.
"""

from __future__ import annotations

import re
from datetime import datetime

from echo.adapters.base import BROWSER_UA

EVENTS_URL = "https://investor.nvidia.com/events-and-presentations/events-and-presentations/default.aspx"
QUARTERLY_URL = "https://investor.nvidia.com/financial-info/quarterly-results/default.aspx"

_WHEN = re.compile(r"([A-Z][a-z]+ \d{1,2}, \d{4}) \d{1,2}:\d{2} [AP]M(?: [A-Z]{2,4})?")
# Text that follows a title on the page; a title ends at the first of these (or at the next date).
_TITLE_END = re.compile(r"\((?:opens|Opens) (?:in|In) (?:new|New) (?:window|Window)\)|Download PDF|Sign up for NVIDIA News")


def parse_event_rows(text: str) -> list[dict]:
    """Rows from the 'Archived Events' text: [{'date': 'YYYY-MM-DD', 'title': str}].

    Rows without a webcast have no '(opens in new window)' marker, so each row is cut at the next date.
    """
    text = re.sub(r"\s+", " ", text)
    start = text.find("Archived Events")
    if start >= 0:
        text = text[start:]
    marks = list(_WHEN.finditer(text))
    rows, seen = [], set()
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        title = _TITLE_END.split(text[m.end():end])[0].strip()
        d = datetime.strptime(m.group(1), "%B %d, %Y").date().isoformat()
        if title and (d, title) not in seen:
            seen.add((d, title))
            rows.append({"date": d, "title": title})
    return rows


def classify_webcast(url: str | None) -> str:
    if not url:
        return "none"
    for key, name in (("video.ibm.com", "ibm_video"), ("youtube.com", "youtube"), ("youtu.be", "youtube"),
                      ("q4inc.com", "q4"), ("webcasts.com", "webcasts"), ("veracast", "veracast"),
                      ("nvidia.com", "nvidia_page")):
        if key in url:
            return name
    return "other"


def _page(p):
    browser = p.chromium.launch(headless=True)
    ctx = browser.new_context(user_agent=BROWSER_UA, viewport={"width": 1380, "height": 900}, locale="en-US")
    return browser, ctx.new_page()


def list_events(years: list[int]) -> list[dict]:
    """Archived events for the given years, each with its detail page and webcast link."""
    from playwright.sync_api import sync_playwright

    out: list[dict] = []
    with sync_playwright() as p:
        browser, page = _page(p)
        for year in years:
            page.goto(EVENTS_URL, wait_until="domcontentloaded", timeout=60_000)
            page.wait_for_timeout(4_000)
            page.query_selector("select").select_option(str(year))
            page.wait_for_timeout(4_000)
            rows = parse_event_rows(page.inner_text("body"))
            links = page.eval_on_selector_all(
                "a[href*='event-details']", "els => els.map(e => [e.innerText.trim(), e.href])")
            by_title = {t: u for t, u in links if t}
            for row in rows:
                row["detail_url"] = by_title.get(row["title"])
                out.append(row)
        for row in out:
            row["webcast_url"] = None
            if row["detail_url"]:
                page.goto(row["detail_url"], wait_until="domcontentloaded", timeout=60_000)
                page.wait_for_timeout(2_500)
                hrefs = page.eval_on_selector_all(
                    "a[href]", "els => els.filter(e => /webcast/i.test(e.innerText)).map(e => e.href)")
                row["webcast_url"] = hrefs[0] if hrefs else None
            row["webcast_host"] = classify_webcast(row["webcast_url"])
        browser.close()
    return out


def list_transcripts(years: list[int]) -> list[dict]:
    """Earnings-call transcript PDFs listed on the quarterly results page: [{'fiscal_year', 'title', 'url'}]."""
    from playwright.sync_api import sync_playwright

    out: list[dict] = []
    with sync_playwright() as p:
        browser, page = _page(p)
        for fy in years:
            page.goto(QUARTERLY_URL, wait_until="domcontentloaded", timeout=60_000)
            page.wait_for_timeout(4_000)
            sel = page.query_selector("select")
            if sel is not None:
                try:
                    sel.select_option(str(fy))
                    page.wait_for_timeout(4_000)
                except Exception:  # noqa: BLE001 - year not offered
                    continue
            links = page.eval_on_selector_all("a[href$='.pdf']", "els => els.map(e => [e.innerText.trim(), e.href])")
            for title, url in links:
                if re.search(r"transcript|earnings[- ]call", title + " " + url, re.I) and url not in {o["url"] for o in out}:
                    out.append({"fiscal_year": fy, "title": title, "url": url})
        browser.close()
    return out
