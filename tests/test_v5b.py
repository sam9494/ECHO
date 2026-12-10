"""v5b (DECISIONS.md P1-48): panels and conferences join the corpus, found with the keynotes' voiceprint."""

import pytest

from echo import corpus
from echo.answer.generate import hit_passage, with_speakers
from echo.chunking.fixed import Chunk
from echo.evaluation import questions as Q
from echo.evaluation import run as R
from echo.search import embed
from echo.search.fts import Hit
from echo.text import context as ctx
from echo.text import speakers as S

from .test_db import chunk, conn  # noqa: F401  (conn is a fixture)
from .test_retrieve import EV, WordEmbedder
from .test_speakers import doc


def test_v0_kinds_and_the_v5b_label():
    assert corpus.KINDS["v0"] == {"keynote", "earnings_call"}
    assert corpus.KINDS["v5b"] == {"keynote", "earnings_call", "panel", "conference"}
    with pytest.raises(ValueError, match="diarized"):
        corpus.build(R.ROOT / "data", kinds="v5b")  # panels are never assumed to be him
    with pytest.raises(ValueError):
        corpus.events_of([], "v9")


def test_contexts_of_an_event_already_in_are_found_from_the_v5b_corpus():
    assert ctx.context_base("fixed-100-15+ctx+v5b") == "fixed-100-15"
    assert ctx.context_base("fixed-100-15+ctx") == "fixed-100-15"
    assert ctx.context_base("fixed-100-15+v5b") == "fixed-100-15"


def test_a_conversation_where_the_other_person_talks_longest_still_finds_him_by_voice():
    keynotes = {"k1": doc([(0, 100, "S0")], {"S0": [1.0, 0.0, 0.0]})}
    talk = {"p1": doc([(0, 60, "S0"), (60, 100, "S1")], {"S0": [0.0, 1.0, 0.0], "S1": [0.98, 0.05, 0.0]})}
    voices = S.classify(talk, 0.6, S.voiceprint(keynotes))
    assert {v.cluster for v in voices if v.is_jensen} == {"S1"}  # not the longest speaker


def test_unsure_speakers_and_events_without_him_are_left_out_with_a_reason():
    vp = [1.0, 0.0]
    docs = {"ok": doc([(0, 9, "A"), (9, 20, "B")], {"A": [1.0, 0.0], "B": [0.0, 1.0]}),
            "unsure": doc([(0, 9, "A"), (9, 20, "B")], {"A": [1.0, 0.0], "B": [0.5, 0.866]}),  # cosine 0.5
            "absent": doc([(0, 9, "B")], {"B": [0.0, 1.0]})}
    voices = S.classify(docs, 0.6, vp)
    assert [v.unsure for v in voices if v.event_id == "unsure"] == [False, True]
    keep, why = S.usable(voices, {"ok", "unsure", "absent", "never"})
    assert keep == {"ok"}
    assert why["unsure"].startswith("unsure: B 0.50") and why["absent"] == "no speaker matches his voiceprint"
    assert why["never"] == "not diarized"


def mkhit(kind, speakers):
    c = Chunk(id="c", chunker="fixed-100-15+ctx+v5b", source_sha256="s", event_id="e", turn_index=0, ordinal=0,
              speaker_id="jensen-huang", speaker_status="assumed", section="keynote", text="we did it", start_s=1.0,
              end_s=2.0, speakers=speakers)
    return Hit(chunk=c, rank=1, score=1.0, event_title="T", event_date="2025-01-01", event_url="u", event_kind=kind)


def test_a_panel_passage_that_is_all_his_says_he_was_found_by_voice_and_a_keynote_one_stays_as_in_v5c():
    his = [(0, S.JENSEN)]
    panel = with_speakers(mkhit("panel", his), only_others=True)
    assert 'speaker="Jensen Huang (voice-matched)"' in hit_passage(0, panel)
    keynote = mkhit("keynote", his)
    assert with_speakers(keynote, only_others=True) is keynote
    assert "(assumed from keynote captions" in hit_passage(0, keynote)


def test_vectors_of_identical_chunks_are_copied_and_only_new_ones_are_embedded(conn):  # noqa: F811
    old = [chunk("o1", "alpha beta", chunker="fixed-100-15+ctx")]
    new = [chunk("n1", "alpha beta", chunker="fixed-100-15+ctx+v5b"),
           chunk("n2", "gamma delta", chunker="fixed-100-15+ctx+v5b").model_copy(update={"ordinal": 1})]
    corpus.write(conn, [(EV, "u")], old)
    corpus.write(conn, [(EV, "u")], new)
    e = WordEmbedder()
    embed.embed_missing(conn, e, "fixed-100-15+ctx")
    assert embed.copy_vectors(conn, "fake", "fixed-100-15+ctx", "fixed-100-15+ctx+v5b") == 1
    assert embed.coverage(conn, "fake", "fixed-100-15+ctx+v5b") == (1, 2)
    assert embed.embed_missing(conn, e, "fixed-100-15+ctx+v5b") == 1


def test_v5b_differs_from_v5c_only_in_its_corpus():
    v5c = R.load_config(R.ROOT / "config" / "v5c.yaml")
    v5b = R.load_config(R.ROOT / "config" / "v5b.yaml")
    assert {k for k, v in v5b.model_dump().items() if v5c.model_dump()[k] != v} == {"version", "chunker"}


def test_the_panel_set_loads():
    qs = Q.load(R.ROOT / "eval" / "panels.yaml")
    assert len(qs) == 12 and sum(q.answerable for q in qs) == 8 and sum(bool(q.trap) for q in qs) == 7
