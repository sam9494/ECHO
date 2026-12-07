"""WhisperX transcripts → Turns → chunks (DECISIONS.md P1-20). The fixture is made up, not a real transcript."""

from datetime import date

import pytest

from echo import corpus
from echo.chunking.fixed import chunk_turn
from echo.models import Event, SourceRef
from echo.text import transcript

from .test_db import conn  # noqa: F401  (fixture)

DOC = {"segments": [
    {"start": 10.0, "end": 12.5, "text": "Hello, everyone.",
     "words": [{"word": "Hello,", "start": 10.0, "end": 10.4, "score": 0.9},
               {"word": "everyone.", "start": 10.5, "end": 11.2, "score": 0.8}]},
    {"start": 20.0, "end": 23.0, "text": "We shipped 100 units.",
     "words": [{"word": "We", "start": 20.0, "end": 20.2}, {"word": "shipped", "start": 20.3, "end": 20.8},
               {"word": "100"},  # the aligner gives numbers no time
               {"word": "units.", "start": 21.6, "end": 22.0}, {"word": " "}]},
]}


def test_every_word_keeps_its_time_and_punctuation():
    toks = transcript.tokens(DOC)
    assert [t.text for t in toks] == ["Hello,", "everyone.", "We", "shipped", "100", "units."]
    assert (toks[0].t_s, toks[0].t_end_s) == (10.0, 10.4)
    assert (toks[4].t_s, toks[4].t_end_s) == (20.8, 20.8)  # untimed word: the previous word's end
    assert all(a.t_s <= b.t_s for a, b in zip(toks, toks[1:]))


def test_a_keynote_is_one_turn_with_an_assumed_speaker_and_chunks_carry_the_source_label():
    [turn] = transcript.turns(DOC, source_sha256="aud", event_id="e", speaker_id="jensen-huang")
    assert turn.speaker_status == "assumed" and turn.section == "keynote"
    chunks = chunk_turn(turn, size=4, overlap=1, label="+whisperx")
    assert chunks[0].chunker == "fixed-4-1+whisperx" and chunks[0].start_s == 10.0
    assert chunks[0].id != chunk_turn(turn, size=4, overlap=1)[0].id
    assert transcript.turns({"segments": []}, source_sha256="a", event_id="e", speaker_id="j") == []


def test_both_corpora_live_side_by_side(conn):  # noqa: F811
    ev = Event(id="2025-01-01-test", title="Test", date=date(2025, 1, 1), kind="keynote", speakers=["jensen-huang"],
               sources=[SourceRef(adapter="youtube", url="https://www.youtube.com/watch?v=x", tier="T1")])
    [turn] = transcript.turns(DOC, source_sha256="aud", event_id=ev.id, speaker_id="jensen-huang")
    corpus.write(conn, [(ev, "u")], chunk_turn(turn, 4, 1))
    corpus.write(conn, [(ev, "u")], chunk_turn(turn, 4, 1, "+whisperx"))
    counts = dict(conn.execute("SELECT chunker, count(*) FROM chunks GROUP BY 1").fetchall())
    assert counts == {"fixed-4-1": 2, "fixed-4-1+whisperx": 2}


def test_build_refuses_to_mix_sources_when_transcripts_are_missing(tmp_path):
    with pytest.raises(ValueError):
        corpus.build(tmp_path, text="youtube")
