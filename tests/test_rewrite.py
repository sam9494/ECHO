"""v7b: rewriting the question before retrieval (DECISIONS.md P1-26), with a scripted model, a fake embedder and a
fake reranker."""

import pytest

from echo import corpus
from echo.evaluation import run as R
from echo.llm import LLM, Reply
from echo.search.retrieve import Retrieval, find, retrieve
from echo.search.rewrite import Rewrites, rewrite

from .test_db import chunk, conn  # noqa: F401  (conn is a fixture)
from .test_rerank import OverlapReranker
from .test_retrieve import EV, WordEmbedder

PRICES = {"fake:m": {"input": 1, "output": 1}}


class Scripted:
    """Returns the given queries as the model's rewrite, or fails."""

    def __init__(self, queries=None, fail=False):
        self.queries, self.fail, self.seen = queries or [], fail, []

    def call(self, model, system, messages, schema, max_tokens, effort):
        self.seen.append((system, messages[0]["content"]))
        if self.fail:
            raise RuntimeError("refresh failed")
        return Reply(output=Rewrites(queries=self.queries), input_tokens=100, output_tokens=20)


def llm(backend, rows=None):
    return LLM((rows if rows is not None else []).append, {"fake": backend}, PRICES)


R7B = Retrieval(method="hybrid", embedder="fake", k=2, reranker="fake-rr", rerank_top=10,
                rewrite="rewrite_v1", rewrite_model="fake:m")


def corpus_with_dynamo(conn):  # noqa: F811
    corpus.write(conn, [(EV, "u")], [
        chunk("dyn", "We call it Dynamo for a good reason. The dynamo started the last industrial revolution."),
        chunk("m1", "Our software runs every AI factory in the world."),
        chunk("m2", "This old machine room is where we build software."),
    ])


def test_rewrite_dedupes_caps_and_logs(conn):  # noqa: F811
    rows = []
    b = Scripted(["Dynamo", "dynamo", "  ", "Why is it called Dynamo?", "NVIDIA Dynamo", "x"])
    rw = rewrite(llm(b, rows), "Why is it called Dynamo?", model="fake:m")
    assert rw.queries == ["Dynamo", "NVIDIA Dynamo", "x"] and rw.error is None  # no repeats, not the question
    assert rows[0]["purpose"] == "rewrite" and rw.cost_usd == pytest.approx(120 / 1e6)  # prices are per million tokens
    assert "Write queries, not answers" in b.seen[0][0]


class KnowsDynamo:
    """A stand-in reranker that, like the real one, sees that a dynamo is an old electrical machine."""
    name = "fake-rr"

    def __init__(self):
        self.questions = []

    def score(self, question, texts):
        self.questions.append(question)
        return [10.0 if "dynamo" in t.lower() and "electrical machine" in question else 1.0 for t in texts]


FTS7B = R7B.model_copy(update={"method": "fts", "embedder": None})


def test_a_rewrite_finds_what_the_question_alone_misses(conn):  # noqa: F811
    corpus_with_dynamo(conn)
    q = "Why is the AI factory software named after an old electrical machine?"
    alone = retrieve(conn, q, FTS7B, reranker=KnowsDynamo())
    assert "dyn" not in {h.chunk.id for h in alone}  # no word in common: full-text search never sees it
    rr = KnowsDynamo()
    f = find(conn, q, FTS7B, reranker=rr, llm=llm(Scripted(["NVIDIA Dynamo name reason", "dynamo industrial revolution"])))
    assert f.hits[0].chunk.id == "dyn"
    assert f.rewrites == ["NVIDIA Dynamo name reason", "dynamo industrial revolution"] and f.cost_usd > 0
    assert rr.questions == [q]  # the reranker scores against the original question, not a rewrite


def test_when_rewriting_fails_the_question_is_searched_alone(conn):  # noqa: F811
    corpus_with_dynamo(conn)
    q = "Why is the AI factory software named after an old electrical machine?"
    f = find(conn, q, R7B, WordEmbedder(), OverlapReranker(), llm=llm(Scripted(fail=True)))
    assert f.rewrites == [] and "refresh failed" in f.error
    assert [h.chunk.id for h in f.hits] == [h.chunk.id for h in retrieve(conn, q, R7B, WordEmbedder(), OverlapReranker())]


def test_without_rewriting_find_is_retrieve(conn):  # noqa: F811
    corpus_with_dynamo(conn)
    r = R7B.model_copy(update={"rewrite": None, "rewrite_model": None})
    f = find(conn, "software", r, WordEmbedder(), OverlapReranker())
    assert f.rewrites == [] and f.cost_usd == 0
    assert [h.chunk.id for h in f.hits] == [h.chunk.id for h in retrieve(conn, "software", r, WordEmbedder(), OverlapReranker())]
    with pytest.raises(ValueError, match="LLM"):
        find(conn, "software", R7B, WordEmbedder(), OverlapReranker())
    with pytest.raises(ValueError):
        Retrieval(method="fts", rewrite="rewrite_v1")


def test_the_answer_carries_the_rewrites_and_their_cost(conn):  # noqa: F811
    from echo.answer.generate import Answer, AnswerSentence, answer

    from .test_db import ScriptedBackend
    corpus_with_dynamo(conn)

    class Both:
        """Rewrites first, then answers."""
        def __init__(self):
            self.rw, self.ans = Scripted(["NVIDIA Dynamo"]), ScriptedBackend(
                Answer(found=True, sentences=[AnswerSentence(text='He said "We call it Dynamo for a good reason."',
                                                             citations=["p1"])]))

        def call(self, model, system, messages, schema, max_tokens, effort):
            return (self.rw if schema is Rewrites else self.ans).call(model, system, messages, schema, max_tokens, effort)
    rows = []
    res = answer(conn, llm(Both(), rows), "Why the old machine name?", model="fake:m", retrieval=R7B,
                 embedder=WordEmbedder(), reranker=OverlapReranker())
    assert res.rewrites == ["NVIDIA Dynamo"] and [r["purpose"] for r in rows] == ["rewrite", "answer"]
    assert res.cost_usd == pytest.approx(sum(r["cost_usd"] for r in rows)) and res.retrieval_ms is not None


def test_v7b_differs_from_v7_only_in_rewriting_and_old_hashes_stay():
    assert R.config_hash(R.load_config(R.ROOT / "config" / "v1.yaml")) == "efb65d9d28a5"
    v7 = R.load_config(R.ROOT / "config" / "v7.yaml")
    v7b = R.load_config(R.ROOT / "config" / "v7b.yaml")
    assert {k for k, v in v7b.model_dump().items() if v7.model_dump()[k] != v} == {"version", "rewrite", "rewrite_model"}
    assert v7b.retrieval().rewrite == "rewrite_v1" and v7.retrieval().rewrite is None


# ---------- v7c: the reranker scores against the question and the rewrites (P1-29) ----------

class KnowsOnlyDynamo(KnowsDynamo):
    """Like the real reranker on s04: it does not link "old electrical machine" to Dynamo by itself, so on the
    question alone it prefers passages sharing its words."""

    def score(self, question, texts):
        self.questions.append(question)
        words = set(question.lower().replace("?", "").split())
        return [10.0 if "dynamo" in t.lower() and "dynamo" in question.lower()
                else float(len(words & set(t.lower().replace(".", "").split()))) for t in texts]


def test_v7c_reranks_against_the_question_and_the_rewrites(conn):  # noqa: F811
    corpus_with_dynamo(conn)
    q = "Why is the AI factory software named after an old electrical machine?"
    rw = ["NVIDIA Dynamo name reason", "dynamo industrial revolution"]
    v7b = FTS7B.model_copy(update={"k": 1})
    v7c = v7b.model_copy(update={"rerank_query": "question+rewrites"})
    rr_b, rr_c = KnowsOnlyDynamo(), KnowsOnlyDynamo()
    got_b = find(conn, q, v7b, reranker=rr_b, llm=llm(Scripted(rw)))
    got_c = find(conn, q, v7c, reranker=rr_c, llm=llm(Scripted(rw)))
    assert rr_b.questions == [q] and rr_c.questions == [q + "\n" + "\n".join(rw)]
    assert got_c.hits[0].chunk.id == "dyn" and got_b.hits[0].chunk.id != "dyn"


def test_v7c_without_rewrites_reranks_against_the_question(conn):  # noqa: F811
    corpus_with_dynamo(conn)
    rr = KnowsOnlyDynamo()
    v7c = FTS7B.model_copy(update={"rerank_query": "question+rewrites"})
    f = find(conn, "Why the software name?", v7c, reranker=rr, llm=llm(Scripted(fail=True)))
    assert f.error and rr.questions == ["Why the software name?"]


def test_v7c_differs_from_v7b_only_in_the_rerank_query_and_old_hashes_stay():
    hashes = {v: R.config_hash(R.load_config(R.ROOT / "config" / f"{v}.yaml")) for v in ("v0", "v1", "v7b")}
    assert hashes["v0"] == "f296a0be4c00" and hashes["v1"] == "efb65d9d28a5"
    v7b = R.load_config(R.ROOT / "config" / "v7b.yaml")
    v7c = R.load_config(R.ROOT / "config" / "v7c.yaml")
    assert {k for k, v in v7c.model_dump().items() if v7b.model_dump()[k] != v} == {"version", "rerank_query"}
    assert v7c.retrieval().rerank_query == "question+rewrites" and v7b.retrieval().rerank_query == "question"
