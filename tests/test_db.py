"""Migrations and full-text search against a real PostgreSQL. Skipped when no database is reachable."""

from datetime import date

import pytest

from echo import corpus, db
from echo.chunking.fixed import Chunk
from echo.models import Event, SourceRef
from echo.search.fts import search

pytestmark = pytest.mark.db


@pytest.fixture
def conn():
    import psycopg

    try:
        c = psycopg.connect(db.url(), connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("no PostgreSQL reachable")
    c.execute("CREATE SCHEMA IF NOT EXISTS test_echo")
    c.execute("DROP SCHEMA test_echo CASCADE")
    c.execute("CREATE SCHEMA test_echo")
    c.execute("SET search_path TO test_echo, public")  # public: where pgvector's type lives once the real db has it
    c.commit()
    db.migrate(c)
    yield c
    c.rollback()
    c.execute("DROP SCHEMA test_echo CASCADE")
    c.commit()
    c.close()


def chunk(cid, text, chunker="fixed-100-15"):
    return Chunk(id=cid, chunker=chunker, source_sha256="s", event_id="2025-01-01-test", turn_index=0, ordinal=0,
                 speaker_id="jensen-huang", speaker_status="assumed", section="keynote", text=text, start_s=1.0, end_s=2.0)


def test_migrations_are_idempotent(conn):
    assert db.migrate(conn) == []


def test_search_ors_question_words_and_ranks(conn):
    ev = Event(id="2025-01-01-test", title="Test", date=date(2025, 1, 1), kind="keynote", speakers=["jensen-huang"],
               sources=[SourceRef(adapter="youtube", url="https://www.youtube.com/watch?v=x", tier="T1")])
    chunks = [chunk("a", "Quantum computers will be useful in fifteen years."),
              chunk("b", "Robots and quantum error correction."),
              chunk("c", "Nothing relevant here at all."),
              chunk("d", "Quantum quantum computers", chunker="other")]
    corpus.write(conn, [(ev, "https://www.youtube.com/watch?v=x")], chunks)
    hits = search(conn, "How long until quantum computers are useful?")
    assert [h.chunk.id for h in hits] == ["a", "b"]
    assert hits[0].rank == 1 and hits[0].event_title == "Test"
    assert search(conn, "the of and") == []
    corpus.write(conn, [(ev, "u")], [chunk("a", "rewritten")])  # rebuilding replaces that chunker's chunks
    assert conn.execute("SELECT count(*) FROM chunks WHERE chunker='fixed-100-15'").fetchone()[0] == 1


class ScriptedBackend:
    """Returns a fixed answer, as the model would."""

    def __init__(self, answer):
        self.answer, self.seen = answer, []

    def call(self, model, system, messages, schema, max_tokens, effort):
        from echo.llm import Reply

        self.seen.append(messages[0]["content"])
        return Reply(output=self.answer, input_tokens=500, output_tokens=50)


def test_answer_end_to_end_with_a_scripted_model(conn):
    from echo.answer.generate import Answer, AnswerSentence, answer
    from echo.llm import LLM

    ev = Event(id="2025-01-01-test", title="Test", date=date(2025, 1, 1), kind="keynote", speakers=["jensen-huang"],
               sources=[SourceRef(adapter="youtube", url="https://www.youtube.com/watch?v=x", tier="T1")])
    corpus.write(conn, [(ev, "u")], [chunk("a", "Quantum computers will be useful in fifteen years, probably.")])
    prices = {"fake:m": {"input": 1, "output": 1}}

    good = Answer(found=True, sentences=[AnswerSentence(text='He said they "will be useful in fifteen years, probably."', citations=["p1"])])
    backend = ScriptedBackend(good)
    rows = []
    res = answer(conn, LLM(rows.append, {"fake": backend}, prices), "When will quantum computers be useful?", model="fake:m")
    assert res.shown and res.violations == [] and res.chunk_for("p1").chunk.id == "a"
    assert 'id="p1"' in backend.seen[0] and "not verified" in backend.seen[0]
    assert rows[0]["purpose"] == "answer" and res.cost_usd > 0

    bad = Answer(found=True, sentences=[AnswerSentence(text='He said "in ten years".', citations=["p1"])])
    res = answer(conn, LLM(rows.append, {"fake": ScriptedBackend(bad)}, prices), "When are quantum computers useful?", model="fake:m")
    assert not res.shown and [v.kind for v in res.violations] == ["quote_not_found"]

    n = len(rows)
    res = answer(conn, LLM(rows.append, {"fake": ScriptedBackend(bad)}, prices), "When?", model="fake:m")
    assert res.hits == [] and not res.answer.found and len(rows) == n  # nothing retrieved: no model call


def test_context_is_searched_but_old_chunks_index_as_before(conn):
    ev = Event(id="2025-01-01-test", title="Test", date=date(2025, 1, 1), kind="keynote", speakers=["jensen-huang"],
               sources=[SourceRef(adapter="youtube", url="https://www.youtube.com/watch?v=x", tier="T1")])
    plain = chunk("a", "We don't have anything at the moment.")
    asked = chunk("b", "We don't have anything at the moment.", chunker="sent").model_copy(
        update={"context": "Is there a new chip for China after the H20?"})
    corpus.write(conn, [(ev, "u")], [plain, asked])
    same = conn.execute("SELECT tsv = to_tsvector('english', text) FROM chunks WHERE id = 'a'").fetchone()[0]
    assert same  # no context: the same tsvector as before migration 004
    assert [h.chunk.id for h in search(conn, "chip for China", chunker="sent")] == ["b"]
    assert search(conn, "chip for China") == []
    assert conn.execute("SELECT context FROM chunks WHERE id = 'b'").fetchone()[0].startswith("Is there")
