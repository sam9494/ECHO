import pytest

from echo.registry import RegistryError, known_speakers, load_aliases, load_events, load_tenures


def test_committed_registry_is_valid():
    events, aliases, tenures = load_events(), load_aliases(), load_tenures()
    assert len(events) >= 40
    assert {s for e in events for s in e.speakers} <= known_speakers(aliases)
    assert tenures


def test_committed_registry_records_the_november_2026_gap():
    ceo = [t for t in load_tenures() if t.speaker_id == "jensen-huang" and t.role == "President and CEO"]
    assert [(str(t.start), str(t.end)) for t in ceo] == [("1993-01-01", "2026-11-11"), ("2026-11-22", "None")]


def test_duplicate_event_ids_are_rejected(tmp_path):
    entry = """
- id: 2025-01-07-x
  title: x
  date: 2025-01-07
  kind: keynote
  speakers: [a]
  sources: [{adapter: pdf, url: "https://example.com/a.pdf", tier: T2}]
"""
    p = tmp_path / "events.yaml"
    p.write_text(entry + entry)
    with pytest.raises(RegistryError, match="duplicate"):
        load_events(p)


def test_one_alias_cannot_name_two_people(tmp_path):
    p = tmp_path / "aliases.yaml"
    p.write_text("""
- {speaker_id: a, name: Sam, seen_in: "https://example.com"}
- {speaker_id: b, name: sam, seen_in: "https://example.com"}
""")
    with pytest.raises(RegistryError, match="points to both"):
        load_aliases(p)


def test_overlapping_tenures_are_rejected(tmp_path):
    p = tmp_path / "tenures.yaml"
    p.write_text("""
- {speaker_id: a, org: o, role: CEO, start: 2020-01-01, source_url: "https://example.com"}
- {speaker_id: a, org: o, role: CEO, start: 2022-01-01, source_url: "https://example.com"}
""")
    with pytest.raises(RegistryError, match="overlapping"):
        load_tenures(p)


def test_kress_was_cfo_and_interim_ceo_at_once():
    from datetime import date

    def roles_on(day):
        return {t.role for t in load_tenures()
                if t.speaker_id == "colette-kress" and t.start <= day and (t.end is None or day <= t.end)}

    assert roles_on(date(2026, 11, 17)) == {"EVP and CFO", "Interim CEO"}
    assert roles_on(date(2026, 12, 1)) == {"EVP and CFO"}
