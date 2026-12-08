"""v1 retrieval (DECISIONS.md P1-15): RRF, config hashing, vectors in PostgreSQL with a fake embedder, and
per-answer cost (DEBT D-022). The real BGE-M3 is not loaded here: it needs torch and a 2.3 GB model."""

import hashlib
import math
import threading
from datetime import date

import pytest

from echo import corpus
from echo.evaluation import run as R
from echo.llm import LLM, Reply
from echo.models import Event, SourceRef
from echo.search import embed
from echo.search.retrieve import Retrieval, retrieve, rrf

from .test_db import chunk, conn  # noqa: F401  (conn is a fixture)


# ---------- RRF ----------

def test_rrf_scores_are_sums_of_reciprocal_ranks():
    fused = dict(rrf([["a", "b"], ["b", "c"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61) and fused["c"] == pytest.approx(1 / 62)


def test_rrf_puts_what_both_lists_found_first_and_breaks_ties_by_id():
    assert [i for i, _ in rrf([["a", "x"], ["y", "x"]])] == ["x", "a", "y"]
    assert [i for i, _ in rrf([["b"], ["a"]])] == ["a", "b"]


def test_small_k_favours_a_single_first_place():
    lists = [["solo", "m1", "m2", "both"], ["n1", "n2", "both", "solo2"]]
    order = lambda k: [i for i, _ in rrf(lists, k=k)]  # noqa: E731
    assert order(1).index("solo") < order(1).index("both")
    assert order(60)[0] == "both"


def test_vector_retrieval_needs_an_embedder():
    with pytest.raises(ValueError):
        Retrieval(method="hybrid")


# ---------- config ----------

def test_v0_config_hash_is_unchanged_by_the_new_fields():
    assert R.config_hash(R.load_config(R.ROOT / "config" / "v0.yaml")) == "f296a0be4c00"


def test_v1_configs_differ_from_v0_only_in_retrieval():
    v0 = R.load_config(R.ROOT / "config" / "v0.yaml").model_dump()
    for name, method in [("v1", "hybrid"), ("v1-vector", "vector")]:
        cfg = R.load_config(R.ROOT / "config" / f"{name}.yaml")
        diff = {k for k, v in cfg.model_dump().items() if v0[k] != v}
        assert diff == {"version", "retriever", "embedder"}
        assert cfg.retrieval().method == method and cfg.retrieval().embedder == "bge-m3"


# ---------- vectors in PostgreSQL, with a fake embedder ----------

class WordEmbedder:
    """A stand-in for BGE-M3: a bag of hashed words, unit length. Close vectors share words."""
    name = "fake"
    dim = 64

    def __init__(self, synonyms=None):
        self.synonyms = synonyms or {}
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in t.lower().replace("?", "").replace(".", "").split():
                w = self.synonyms.get(w, w)
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


EV = Event(id="2025-01-01-test", title="Test", date=date(2025, 1, 1), kind="keynote", speakers=["jensen-huang"],
           sources=[SourceRef(adapter="youtube", url="https://www.youtube.com/watch?v=x", tier="T1")])


def test_embed_missing_is_incremental_and_rebuilding_chunks_drops_their_vectors(conn):  # noqa: F811
    corpus.write(conn, [(EV, "u")], [chunk("a", "alpha beta"), chunk("b", "gamma delta"), chunk("z", "other", chunker="x")])
    e = WordEmbedder()
    assert embed.coverage(conn, "fake", "fixed-100-15") == (0, 2)
    assert embed.embed_missing(conn, e, "fixed-100-15") == 2
    assert embed.embed_missing(conn, e, "fixed-100-15") == 0
    v1 = embed.version_in_db(conn, "fake", "fixed-100-15")
    corpus.write(conn, [(EV, "u")], [chunk("a", "alpha beta")])
    assert embed.coverage(conn, "fake", "fixed-100-15") == (0, 1)
    embed.embed_missing(conn, e, "fixed-100-15")
    assert embed.version_in_db(conn, "fake", "fixed-100-15") != v1


def test_hybrid_finds_a_paraphrase_that_full_text_misses(conn):  # noqa: F811
    # the answer says "revenue"; the question says "sales". Only the embedder knows they mean the same.
    chunks = [chunk("gold", "Our revenue grew enormously this quarter."),
              chunk("n1", "Sales of popcorn at the keynote."),
              chunk("n2", "We had record attendance at the event."),
              chunk("n3", "The weather was nice.")]
    corpus.write(conn, [(EV, "u")], chunks)
    e = WordEmbedder({"sales": "revenue", "rise": "grew", "much": "enormously"})
    embed.embed_missing(conn, e, "fixed-100-15")
    q = "How much did sales rise?"
    fts_ids = [h.chunk.id for h in retrieve(conn, q, Retrieval(k=2))]
    vec = retrieve(conn, q, Retrieval(method="vector", embedder="fake", k=2), e)
    hyb = retrieve(conn, q, Retrieval(method="hybrid", embedder="fake", k=2, candidates=4), e)
    assert "gold" not in fts_ids
    assert vec[0].chunk.id == "gold" and 0 < vec[0].score <= 1
    assert "gold" in [h.chunk.id for h in hyb]
    assert [h.rank for h in hyb] == [1, 2] and hyb[0].event_title == "Test"
    with pytest.raises(ValueError):
        retrieve(conn, q, Retrieval(method="vector", embedder="bge-m3"), e)  # wrong embedder loaded


# ---------- per-answer cost (DEBT D-022) ----------

class SlowBackend:
    def __init__(self, tokens):
        self.tokens = tokens

    def call(self, model, system, messages, schema, max_tokens, effort):
        threading.Event().wait(0.01)
        return Reply(output="ok", input_tokens=self.tokens, output_tokens=0)


def test_each_call_reports_its_own_cost_even_when_others_run_at_the_same_time():
    llm = LLM(lambda row: None, {"a": SlowBackend(1_000_000), "b": SlowBackend(3_000_000)},
              {"a:m": {"input": 1, "output": 1}, "b:m": {"input": 1, "output": 1}})
    got = {}

    def go(p):
        got[p] = [llm.call(purpose="x", model=f"{p}:m", prompt_version="v", messages=[]).cost_usd for _ in range(5)]
    ts = [threading.Thread(target=go, args=(p,)) for p in "ab"]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert got == {"a": [1.0] * 5, "b": [3.0] * 5}
    assert llm.spent_usd == pytest.approx(20.0)


def test_vectors_are_of_text_and_context_and_the_version_tracks_the_context(conn):  # noqa: F811
    class Recorder(WordEmbedder):
        def embed(self, texts):
            self.seen = texts
            return super().embed(texts)
    e = Recorder()
    corpus.write(conn, [(EV, "u")], [chunk("a", "alpha"), chunk("b", "beta").model_copy(update={"context": "why?"})])
    embed.embed_missing(conn, e, "fixed-100-15")
    assert sorted(e.seen) == ["alpha", "beta\n\nQuestion: why?"]
    v1 = embed.version_in_db(conn, "fake", "fixed-100-15")
    corpus.write(conn, [(EV, "u")], [chunk("a", "alpha"), chunk("b", "beta").model_copy(update={"context": "how?"})])
    embed.embed_missing(conn, e, "fixed-100-15")
    assert embed.version_in_db(conn, "fake", "fixed-100-15") != v1
