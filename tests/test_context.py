"""v7d: LLM-written search-only context per chunk (DECISIONS.md P1-31), with a scripted model."""

import asyncio
import json
import threading
from datetime import date

import pytest

from echo import corpus
from echo.chunking.fixed import chunk_turn
from echo.evaluation import questions as Q
from echo.evaluation import run as R
from echo.llm import LLM, DbSink, LLMError, Reply
from echo.models import Event, SourceRef
from echo.text import context as ctx
from echo.text.models import Token, Turn

from .test_db import ScriptedBackend, chunk, conn  # noqa: F401  (conn is a fixture)
from .test_rerank import OverlapReranker
from .test_retrieve import EV as EV0

PRICES = {"fake:m": {"input": 1, "output": 1, "cache_write": 1.25, "cache_read": 0.1}, "fake:nocache": {"input": 1, "output": 1}}
EV = Event(id="2025-05-28-test-call", title="Test call", date=date(2025, 5, 28), kind="earnings_call",
           speakers=["jensen-huang"], sources=[SourceRef(adapter="pdf", url="https://example.com/x.pdf", tier="T1")])


class Cached:
    """Like the API with prompt caching: the first call writes the transcript to the cache, later calls read it."""

    def __init__(self, reads=True, fail_on=()):
        self.reads, self.fail_on, self.seen, self.lock = reads, set(fail_on), [], threading.Lock()

    def call(self, model, system, messages, schema, max_tokens, effort):
        passage = messages[0]["content"][1]["text"]
        with self.lock:
            first = not self.seen
            self.seen.append(messages)
        if any(f in passage for f in self.fail_on):
            raise RuntimeError("overloaded")
        cached = 0 if first or not self.reads else 1000
        return Reply(output=ctx.ChunkContext(context=f"About {passage.split()[1]}."), input_tokens=50, output_tokens=20,
                     cache_write_tokens=1000 if first else 0, cache_read_tokens=cached)


def turns():
    def toks(text):
        return [Token(text=w, t_s=None, t_end_s=None, page=13) for w in text.split()]
    return [Turn(source_sha256="pdf1", event_id=EV.id, index=0, speaker_id="joe-moore", speaker_status="labeled",
                 section="qa", tokens=toks("Is there a new chip for China after the H20?")),
            Turn(source_sha256="pdf1", event_id=EV.id, index=1, speaker_id="jensen-huang", speaker_status="labeled",
                 section="qa", tokens=toks(" ".join(f"w{i}" for i in range(250))))]


def jensen_chunks():
    return chunk_turn(turns()[1], 100, 15)


# ---------- cost and logging ----------

def test_cached_tokens_are_priced_and_logged(conn):  # noqa: F811
    llm = LLM(DbSink(conn), {"fake": Cached()}, PRICES)
    msg = [{"role": "user", "content": [{"type": "text", "text": "T"}, {"type": "text", "text": "<passage>\nx y\n"}]}]
    a = llm.call(purpose="context", model="fake:m", prompt_version="v", messages=msg, log_input={"transcript_sha256": "s"})
    b = llm.call(purpose="context", model="fake:m", prompt_version="v", messages=msg, log_input={"transcript_sha256": "s"})
    assert a.cost_usd == pytest.approx((50 + 20 + 1000 * 1.25) / 1e6) and a.cache_read_tokens == 0
    assert b.cost_usd == pytest.approx((50 + 20 + 1000 * 0.1) / 1e6) and b.cache_read_tokens == 1000
    rows = conn.execute("SELECT cache_write_tokens, cache_read_tokens, input FROM llm_calls ORDER BY id").fetchall()
    assert [(w, r) for w, r, _ in rows] == [(1000, 0), (0, 1000)]
    assert rows[0][2]["messages"] == {"transcript_sha256": "s"}  # the transcript is not stored


def test_cached_tokens_without_cache_prices_fail_loudly():
    rows = []
    llm = LLM(rows.append, {"fake": Cached()}, PRICES)
    with pytest.raises(LLMError, match="cache prices"):
        llm.call(purpose="x", model="fake:nocache", prompt_version="v",
                 messages=[{"role": "user", "content": [{}, {"text": "<passage>\na b"}]}])
    assert rows[0]["error"] and rows[0]["cache_write_tokens"] == 1000


# ---------- writing contexts ----------

def test_every_chunk_gets_a_context_once(tmp_path):
    b, rows = Cached(), []
    llm = LLM(rows.append, {"fake": b}, PRICES)
    cs = jensen_chunks()
    st = ctx.write_contexts(llm, tmp_path, EV, turns(), cs, model="fake:m", concurrency=2)
    assert st["written"] == len(cs) == 3 and st["failed"] == 0 and st["cache_read_tokens"] == 2000
    saved = ctx.load(tmp_path, "pdf1", "fixed-100-15", "context_v1")
    assert set(saved) == {"1:0", "1:1", "1:2"} and saved["1:0"] == "About w0."
    sent = b.seen[0][0]["content"]
    assert "[joe-moore] Is there a new chip for China after the H20?" in sent[0]["text"]  # the question is context
    assert sent[0]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in sent[1]
    assert {r["purpose"] for r in rows} == {"context"} and "w5" not in json.dumps(rows[0]["input"]["messages"].get("transcript_sha256"))
    n = len(b.seen)
    assert ctx.write_contexts(llm, tmp_path, EV, turns(), cs, model="fake:m")["written"] == 0 and len(b.seen) == n


def test_failed_chunks_are_left_for_a_rerun(tmp_path):
    cs = jensen_chunks()
    llm = LLM(lambda r: None, {"fake": Cached(fail_on={cs[2].text.split()[-1]})}, PRICES)
    st = ctx.write_contexts(llm, tmp_path, EV, turns(), cs, model="fake:m")
    assert (st["written"], st["failed"]) == (2, 1)
    llm = LLM(lambda r: None, {"fake": Cached()}, PRICES)
    assert ctx.write_contexts(llm, tmp_path, EV, turns(), cs, model="fake:m")["written"] == 1


def test_it_stops_when_the_cache_is_not_hit(tmp_path):
    b = Cached(reads=False)
    with pytest.raises(ctx.CacheMiss):
        ctx.write_contexts(LLM(lambda r: None, {"fake": b}, PRICES), tmp_path, EV, turns(), jensen_chunks(), model="fake:m")
    assert len(b.seen) == 2  # the rest were never sent at the full price


def test_it_stops_over_budget(tmp_path):
    llm = LLM(lambda r: None, {"fake": Cached()}, PRICES)
    with pytest.raises(ctx.OverBudget):
        ctx.write_contexts(llm, tmp_path, EV, turns(), jensen_chunks(), model="fake:m", budget_usd=0.0001)


# ---------- the corpus ----------

def test_the_ctx_corpus_has_the_same_chunks_plus_their_context(tmp_path):
    cs = jensen_chunks()
    ctx.write_contexts(LLM(lambda r: None, {"fake": Cached()}, PRICES), tmp_path, EV, turns(), cs, model="fake:m")
    labelled = chunk_turn(turns()[1], 100, 15, corpus.CONTEXT_LABEL)
    got = corpus.with_contexts(tmp_path, labelled, "context_v1")
    assert [c.chunker for c in got] == ["fixed-100-15+ctx"] * 3 and [c.context for c in got] == ["About w0.", "About w85.", "About w170."]
    same = ("text", "start_s", "end_s", "page_start", "page_end", "ordinal", "turn_index")
    assert [[getattr(c, f) for f in same] for c in got] == [[getattr(c, f) for f in same] for c in cs]
    assert {c.id for c in got}.isdisjoint({c.id for c in cs})
    with pytest.raises(corpus.MissingContexts):
        corpus.with_contexts(tmp_path, labelled, "context_v2")
    with pytest.raises(ValueError):
        corpus.build(tmp_path, qa_question=True, chunk_context="context_v1")


def test_the_answer_model_never_sees_the_context(conn):  # noqa: F811
    from echo.answer.generate import Answer, answer

    corpus.write(conn, [(EV0, "u")], [chunk("a", "We don't have anything at the moment.").model_copy(
        update={"context": "SECRET context about a China chip"})])
    b = ScriptedBackend(Answer(found=False, sentences=[]))
    answer(conn, LLM(lambda r: None, {"fake": b}, {"fake:m": {"input": 1, "output": 1}}), "new chip for China?",
           model="fake:m")
    assert b.seen and "SECRET" not in json.dumps(b.seen)


# ---------- reusing stored rewrites ----------

def test_stored_rewrites_are_reused_without_a_model_call(conn):  # noqa: F811
    corpus.write(conn, [(EV0, "u")], [chunk("dyn", "We call it Dynamo."), chunk("x", "AI factory software.")])
    cfg = R.load_config(R.ROOT / "config" / "v7b.yaml").model_copy(
        update={"retriever": "fts", "embedder": None, "reranker": "fake-rr", "k": 1, "rerank_top": 2})
    q = Q.Question(id="s04", text="Why the old electrical machine name?", kind="unanswerable")

    class NoCalls:
        def call(self, *a):
            raise AssertionError("rewriting again")
    rec, raw = asyncio.run(R._question(q, cfg, "retrieval", [], LLM(lambda r: None, {"anthropic": NoCalls()}, {}), conn,
                                       "r", asyncio.Semaphore(1), None, OverlapReranker(), {"s04": ["Dynamo"]}))
    assert rec["rewrites"] == ["Dynamo"] and raw["hits"][0]["id"] == "dyn"


def test_rewrites_from_is_refused_before_anything_runs():
    # every case must raise before run() connects or calls a model: a test that gets further would spend money
    with pytest.raises(ValueError):
        R.run(R.load_config(R.ROOT / "config" / "v7.yaml"), stage="retrieval", rewrites_from="v7b-20261208T035000Z")
    with pytest.raises(ValueError):
        R.run(R.load_config(R.ROOT / "config" / "v7d.yaml"), stage="judge", rewrites_from="v7b-20261208T035000Z")


def test_an_answer_reuses_stored_rewrites_without_a_rewrite_call(conn):  # noqa: F811
    from echo.answer.generate import Answer, answer
    from echo.search.retrieve import Retrieval
    from echo.search.rewrite import Rewrites
    corpus.write(conn, [(EV0, "u")], [chunk("dyn", "We call it Dynamo."), chunk("x", "AI factory software.")])
    b = ScriptedBackend(Answer(found=False, sentences=[]))
    seen = []

    class OnlyAnswers:
        def call(self, model, system, messages, schema, max_tokens, effort):
            seen.append(schema)
            assert schema is not Rewrites, "rewriting again"
            return b.call(model, system, messages, schema, max_tokens, effort)
    r = Retrieval(method="fts", k=1, reranker="fake-rr", rerank_top=2, rewrite="rewrite_v1", rewrite_model="fake:m")
    res = answer(conn, LLM(lambda x: None, {"fake": OnlyAnswers()}, {"fake:m": {"input": 1, "output": 1}}),
                 "Why the old electrical machine name?", model="fake:m", retrieval=r, reranker=OverlapReranker(),
                 rewrites=["Dynamo"])
    assert res.rewrites == ["Dynamo"] and res.hits[0].chunk.id == "dyn" and len(seen) == 1


def test_v7d_differs_from_v7b_only_in_the_corpus():
    v7b = R.load_config(R.ROOT / "config" / "v7b.yaml")
    v7d = R.load_config(R.ROOT / "config" / "v7d.yaml")
    assert {k for k, v in v7d.model_dump().items() if v7b.model_dump()[k] != v} == {"version", "chunker"}
    assert v7d.chunker == "fixed-100-15+ctx"
    assert R.config_hash(v7b) == "87d00c9db47b"


# ---------- v7e: the reranker reads the context too (P1-33) ----------

class KnowsChina:
    """A stand-in reranker that only sees what the question is about when the passage says "China"."""
    name = "fake-rr"

    def __init__(self):
        self.seen = []

    def score(self, question, texts):
        self.seen.extend(texts)
        return [5.0 if "China" in t else 0.0 for t in texts]


def ctx_corpus(conn):  # noqa: F811
    a = chunk("ans", "We don't have anything at the moment, but we're considering it.", chunker="fixed-100-15+ctx")
    corpus.write(conn, [(EV0, "u")], [
        chunk("other", "The moment we ship it the market grows.", chunker="fixed-100-15+ctx").model_copy(
            update={"context": "About networking."}),
        a.model_copy(update={"context": "Answers whether there is a new chip for China after the H20 ban."}),
    ])


def test_v7e_reranker_reads_context_and_text(conn):  # noqa: F811
    from echo.search.retrieve import Retrieval, retrieve
    ctx_corpus(conn)
    r = Retrieval(method="fts", k=1, chunker="fixed-100-15+ctx", reranker="fake-rr", rerank_top=2)
    plain, rr = KnowsChina(), KnowsChina()
    without = retrieve(conn, "moment", r, reranker=plain)
    got = retrieve(conn, "moment", r.model_copy(update={"rerank_context": True}), reranker=rr)
    assert all("China" not in t for t in plain.seen) and without[0].chunk.id == "other"
    assert ("Answers whether there is a new chip for China after the H20 ban.\n"
            "We don't have anything at the moment, but we're considering it.") in rr.seen
    assert got[0].chunk.id == "ans" and got[0].chunk.text.startswith("We don't")  # the hit's text stays his words


def test_context_carried_by_hits_never_reaches_the_answer_model_or_the_results(conn):  # noqa: F811
    from echo.answer.generate import Answer, AnswerSentence, answer
    from echo.search.retrieve import Retrieval
    ctx_corpus(conn)
    good = Answer(found=True, sentences=[AnswerSentence(text='He said "We don\'t have anything at the moment".',
                                                        citations=["p1"])])
    b = ScriptedBackend(good)
    r = Retrieval(method="fts", k=2, chunker="fixed-100-15+ctx", reranker="fake-rr", rerank_top=2, rerank_context=True)
    res = answer(conn, LLM(lambda x: None, {"fake": b}, {"fake:m": {"input": 1, "output": 1}}), "anything at the moment?",
                 model="fake:m", retrieval=r, reranker=KnowsChina())
    assert res.hits[0].chunk.context  # the hit carries it, for the reranker
    assert "H20" not in json.dumps(b.seen) and "networking" not in json.dumps(b.seen)
    assert res.shown and res.violations == []  # quotes are checked against his words only


def test_v7e_differs_from_v7b_in_the_corpus_and_reranking_and_old_hashes_stay():
    hashes = {v: R.config_hash(R.load_config(R.ROOT / "config" / f"{v}.yaml")) for v in ("v0", "v1", "v7b")}
    assert hashes == {"v0": "f296a0be4c00", "v1": "efb65d9d28a5", "v7b": "87d00c9db47b"}
    v7b = R.load_config(R.ROOT / "config" / "v7b.yaml")
    v7e = R.load_config(R.ROOT / "config" / "v7e.yaml")
    assert {k for k, v in v7e.model_dump().items() if v7b.model_dump()[k] != v} == {
        "version", "chunker", "rerank_top", "rerank_context"}
    assert v7e.retrieval().rerank_context and v7e.retrieval().rerank_top == 30


# ---------- v7f: answer prompt answer_v2 (P1-35) ----------

def test_v7f_differs_from_v7e_only_in_the_prompt_and_keeps_the_hard_rules():
    v7e = R.load_config(R.ROOT / "config" / "v7e.yaml")
    v7f = R.load_config(R.ROOT / "config" / "v7f.yaml")
    assert {k for k, v in v7f.model_dump().items() if v7e.model_dump()[k] != v} == {"version", "prompt"}
    assert R.config_hash(v7e) != R.config_hash(v7f)
    p = (R.PROMPTS / "answer_v2.md").read_text(encoding="utf-8")
    for rule in ("Use only the passages", "cites the passage ids", "copy them exactly", "set found to false",
                 "Do not add facts from memory", "at most 6 sentences"):
        assert rule in p
