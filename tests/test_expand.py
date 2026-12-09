"""v7g (DECISIONS.md P1-38): passages widened with their neighbours' words after retrieval."""

from datetime import date

import pytest

from echo import corpus
from echo.answer.generate import Answer, AnswerResult, AnswerSentence, hit_passage
from echo.answer.verify import verify
from echo.chunking.fixed import Chunk, windows
from echo.evaluation import run as R
from echo.models import Event, SourceRef
from echo.search.expand import expand, overlap_of, start_of, widen
from echo.search.fts import Hit

from .test_db import conn  # noqa: F401  (conn is a fixture)

WORDS = [f"w{i}" for i in range(250)]  # one turn of 250 words, cut 100-15 like the corpus
SPANS = windows(len(WORDS), 100, 15)  # (0,100) (85,185) (170,250)
CHUNKER = "fixed-100-15+ctx"


def text(i: int) -> str:
    a, b = SPANS[i]
    return " ".join(WORDS[a:b])


def mk(i: int, *, turn: int = 0, chunker: str = CHUNKER, timed: bool = True) -> Chunk:
    a, b = SPANS[i]
    return Chunk(id=f"{chunker}-{turn}-{i}", chunker=chunker, source_sha256="s", event_id="2025-01-01-test",
                 turn_index=turn, ordinal=i, speaker_id="jensen-huang", speaker_status="assumed", section="keynote",
                 text=text(i), start_s=float(a) if timed else None, end_s=float(b) if timed else None,
                 page_start=None if timed else 3, page_end=None if timed else 3)


def hit(c: Chunk, rank: int = 1) -> Hit:
    return Hit(chunk=c, rank=rank, score=1.0, event_title="Test", event_date="2025-01-01", event_url="u")


# ---------- pure functions ----------

def test_overlap_is_read_from_fixed_chunker_names_only():
    assert overlap_of("fixed-100-15") == 15 and overlap_of("fixed-100-15+ctx") == 15
    assert overlap_of("fixed-100-15+whisperx") == 15
    for bad in ("sentence-100-30", "fixed-100", "fixed-100-15x"):
        with pytest.raises(ValueError):
            overlap_of(bad)


def test_widen_adds_new_words_only_without_repeating_the_overlap():
    out, skipped, added = widen(text(1), text(0), text(2), overlap=15, words=40)
    assert out.split() == WORDS[45:225]  # 40 before 85, the chunk 85..185, 40 after 185
    assert (skipped, added) == (45, 40)


def test_widen_at_the_edges_of_a_turn_and_with_short_neighbours():
    assert widen(text(0), None, text(1), 15, 40)[0].split() == WORDS[0:140]
    assert widen(text(2), text(1), None, 15, 40)[0].split() == WORDS[130:250]
    out, skipped, added = widen(text(1), text(0), None, 15, 500)  # more than the neighbour has: all of it
    assert out.split() == WORDS[0:185] and (skipped, added) == (0, 85)


def test_widen_leaves_out_a_neighbour_whose_overlap_does_not_match():
    assert widen(text(1), "other words entirely", text(2) + "", 15, 40)[0].split() == WORDS[85:225]
    assert widen(text(1), text(0), None, 15, 0) == (text(1), 0, 0)


def test_start_is_interpolated_inside_the_previous_chunk():
    assert start_of(0.0, 100.0, 100, 45) == pytest.approx(45.0)
    assert start_of(None, None, 100, 45) is None


# ---------- against PostgreSQL ----------

def write(conn, chunks):
    ev = Event(id="2025-01-01-test", title="Test", date=date(2025, 1, 1), kind="keynote", speakers=["jensen-huang"],
               sources=[SourceRef(adapter="youtube", url="https://www.youtube.com/watch?v=x", tier="T1")])
    corpus.write(conn, [(ev, "u")], chunks)


def test_expand_uses_the_same_turn_and_chunker_and_keeps_order(conn):
    others = [mk(i, turn=1) for i in range(3)] + [mk(i, chunker="fixed-100-15") for i in range(3)]
    write(conn, [mk(i) for i in range(3)] + others)
    hits = [hit(mk(2), 1), hit(mk(1), 2), hit(mk(0), 3)]
    out = expand(conn, hits, 40)
    assert [h.chunk.id for h in out] == [h.chunk.id for h in hits] and [h.rank for h in out] == [1, 2, 3]
    assert out[1].shown_text.split() == WORDS[45:225]
    assert out[0].shown_text.split() == WORDS[130:250] and out[2].shown_text.split() == WORDS[0:140]
    assert out[1].chunk == mk(1)  # Recall and MRR read the chunk: untouched
    assert out[1].shown_start_s == pytest.approx(45.0)  # word 45 of chunk 0 (0..100 s)
    assert out[2].shown_start_s == 0.0  # nothing added before: the chunk's own start


def test_expand_keeps_page_chunks_on_their_page(conn):
    write(conn, [mk(i, timed=False) for i in range(3)])
    out = expand(conn, [hit(mk(1, timed=False))], 40)
    assert out[0].shown_text.split() == WORDS[45:225] and out[0].shown_start_s is None
    assert "page 3" in hit_passage(0, out[0])


def test_zero_words_or_no_hits_change_nothing(conn):
    h = [hit(mk(1))]
    assert expand(conn, h, 0) == h and expand(conn, [], 40) == []
    assert h[0].shown_text == text(1) and h[0].shown_start_s == 85.0


# ---------- what the generator, verifier and judges see ----------

def test_a_quote_from_the_added_words_verifies_and_the_judges_see_the_same_passage(conn):
    write(conn, [mk(i) for i in range(3)])
    hits = expand(conn, [hit(mk(1))], 40)
    quote = " ".join(WORDS[190:196])  # only in the words added from chunk 2
    ans = Answer(found=True, sentences=[AnswerSentence(text=f'He said "{quote}".', citations=["p1"])])
    assert verify(ans, {"p1": hits[0].shown_text}) == []
    assert verify(ans, {"p1": hits[0].chunk.text}) != []
    res = AnswerResult(question="q", hits=hits, answer=ans, violations=[], shown=True, latency_ms=1, cost_usd=0.0)
    q = R.Q.Question(id="x1", kind="unanswerable", text="q")
    raw = R.raw_record(q, res)
    rec = {"found": True, "shown": True}
    assert R.JudgeInput.from_raw(q, raw, rec).passages == R.JudgeInput.from_result(q, res).passages
    assert raw["hits"][0]["chunk_start_s"] == 85.0 and "at 0:45" in hit_passage(0, hits[0])


# ---------- config ----------

def test_v7g_differs_from_v7f_only_in_expansion():
    v7f = R.load_config(R.ROOT / "config" / "v7f.yaml")
    v7g = R.load_config(R.ROOT / "config" / "v7g.yaml")
    assert {k for k, v in v7g.model_dump().items() if v7f.model_dump()[k] != v} == {"version", "expand_words"}
    assert v7g.retrieval().expand_words == 40 and v7f.retrieval().expand_words == 0
    assert R.config_hash(v7f) == R.config_hash(R.load_config(R.ROOT / "config" / "v7f.yaml"))
