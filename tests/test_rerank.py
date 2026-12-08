"""v7 re-ranking (DECISIONS.md P1-24) with a fake reranker. The real bge-reranker-v2-m3 is not loaded here:
it needs torch and a 2.3 GB model."""

import pytest

from echo import corpus
from echo.evaluation import run as R
from echo.search.retrieve import Retrieval, rerank, retrieve

from .test_db import chunk, conn  # noqa: F401  (conn is a fixture)
from .test_retrieve import EV, WordEmbedder


class OverlapReranker:
    """A stand-in reranker: scores a passage by how many of the question's words it contains."""
    name = "fake-rr"

    def __init__(self):
        self.seen = []

    def score(self, question, texts):
        self.seen.append(list(texts))
        q = set(question.lower().replace("?", "").split())
        return [float(len(q & set(t.lower().replace(".", "").split()))) for t in texts]


def test_rerank_sorts_by_score_keeps_ties_in_order_and_renumbers():
    from echo.search.fts import Hit
    hits = [Hit(chunk=chunk(c, t), rank=i + 1, score=1.0, event_title="T", event_date="2025-01-01", event_url="u")
            for i, (c, t) in enumerate([("a", "nothing"), ("b", "oracle cloud"), ("c", "oracle"), ("d", "zilch")])]
    out = rerank("oracle cloud?", hits, OverlapReranker(), k=3)
    assert [h.chunk.id for h in out] == ["b", "c", "a"]  # a and d tie at 0: a was ranked first
    assert [h.rank for h in out] == [1, 2, 3] and out[0].score == 2.0


def test_only_the_top_candidates_are_reranked(conn):  # noqa: F811
    corpus.write(conn, [(EV, "u")], [chunk(f"c{i:02d}", "alpha " * (i + 1) + "x " * (3 * i)) for i in range(20)])
    plain = retrieve(conn, "alpha", Retrieval(method="fts", k=20))
    last = plain[-1].chunk  # what full-text search ranks last

    class PrefersLast(OverlapReranker):
        def score(self, question, texts):
            self.seen.append(list(texts))
            return [1.0 if t == last.text else 0.0 for t in texts]
    rr = PrefersLast()
    r = Retrieval(method="fts", k=3, reranker="fake-rr", rerank_top=5)
    got = retrieve(conn, "alpha", r, reranker=rr)
    assert len(rr.seen[0]) == 5 and len(got) == 3
    assert [h.chunk.id for h in got] == [h.chunk.id for h in plain[:3]]  # all tie at 0: the fused order stays
    assert last.id not in {h.chunk.id for h in got}  # outside the top 5: never seen by the reranker
    wide = retrieve(conn, "alpha", r.model_copy(update={"rerank_top": 20}), reranker=PrefersLast())
    assert wide[0].chunk.id == last.id


def test_hybrid_reranks_the_fused_list(conn):  # noqa: F811
    corpus.write(conn, [(EV, "u")], [chunk("a", "alpha beta"), chunk("b", "gamma oracle"), chunk("c", "alpha")])
    r = Retrieval(method="hybrid", embedder="fake", k=2, reranker="fake-rr", rerank_top=3)
    got = retrieve(conn, "oracle alpha", r, WordEmbedder(), OverlapReranker())
    assert len(got) == 2 and {h.chunk.id for h in got} <= {"a", "b", "c"}


def test_a_config_that_names_a_reranker_needs_it():
    r = Retrieval(method="fts", reranker="fake-rr")
    with pytest.raises(ValueError, match="reranker"):
        retrieve(None, "q", r)
    with pytest.raises(ValueError, match="reranker"):
        retrieve(None, "q", r, reranker=type("Other", (), {"name": "other"})())
    with pytest.raises(ValueError):
        Retrieval(method="fts", k=10, reranker="fake-rr", rerank_top=5)


# ---------- config and latency ----------

def test_old_config_hashes_are_unchanged_and_v7_differs_from_v1_only_in_reranking():
    assert R.config_hash(R.load_config(R.ROOT / "config" / "v0.yaml")) == "f296a0be4c00"
    assert R.config_hash(R.load_config(R.ROOT / "config" / "v1.yaml")) == "efb65d9d28a5"
    v1 = R.load_config(R.ROOT / "config" / "v1.yaml").model_dump()
    v7 = R.load_config(R.ROOT / "config" / "v7.yaml")
    assert {k for k, v in v7.model_dump().items() if v1[k] != v} == {"version", "reranker"}
    assert v7.retrieval().reranker == "bge-reranker-v2-m3" and v7.retrieval().rerank_top == 50
    assert R.load_config(R.ROOT / "config" / "v1.yaml").retrieval().reranker is None


def test_p95():
    assert R.p95([]) is None and R.p95([None, 5]) == 5
    assert R.p95(list(range(1, 101))) == 96
    rec = {"kind": "general", "retrieval": {"recall": 1.0, "rr": 1.0}, "retrieval_ms": 1200}
    assert R.summarise([rec], [], "retrieval")["retrieval_latency_p95_ms"] == 1200
