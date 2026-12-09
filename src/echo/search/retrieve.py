"""Which passages an answer is built from: full-text (v0), vector, or both fused with RRF (DECISIONS.md P1-15),
optionally re-ranked (v7, P1-24), optionally searching with rewritten queries too (v7b, P1-26)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, model_validator

from echo.search import fts, vector
from echo.search.embed import Embedder
from echo.search.fts import Hit
from echo.search.rerank import Reranker


class Retrieval(BaseModel):
    method: Literal["fts", "vector", "hybrid"] = "fts"
    k: int = 10
    chunker: str = "fixed-100-15"
    embedder: str | None = None  # required for vector and hybrid
    candidates: int = 50  # hybrid: how many each search contributes before fusing
    rrf_k: int = 60  # RRF's constant, from Cormack et al. 2009; not tuned (DEBT.md D-025)
    reranker: str | None = None  # v7 (P1-24): re-order the top candidates with this model
    rerank_top: int = 50  # how many candidates the reranker sees
    rewrite: str | None = None  # v7b (P1-26): prompt version for rewriting the question into extra queries
    rewrite_model: str | None = None
    # v7c (P1-29): what the reranker scores passages against
    rerank_query: Literal["question", "question+rewrites"] = "question"
    rerank_context: bool = False  # v7e (P1-33): the reranker reads "context\ntext"; nothing else reads context
    expand_words: int = 0  # v7g (P1-38): widen each of the top k with this many words from each neighbour

    @model_validator(mode="after")
    def _needs_embedder(self) -> Retrieval:
        if self.method != "fts" and not self.embedder:
            raise ValueError(f"{self.method} retrieval needs an embedder")
        if self.reranker and self.rerank_top < self.k:
            raise ValueError("rerank_top must be at least k")
        if bool(self.rewrite) != bool(self.rewrite_model):
            raise ValueError("rewrite and rewrite_model go together")
        return self


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(id) = sum over rankings of 1 / (k + rank), rank counted from 1.
    Only ranks are used, so scores on different scales (ts_rank, cosine) need no normalising. Ties break by id."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for i, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + i + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Found(BaseModel):
    """What find() returns: the passages, and the rewritten queries used to find them."""
    hits: list[Hit]
    rewrites: list[str] = []
    cost_usd: float = 0.0  # the rewrite call's
    error: str | None = None  # rewriting failed: the question was searched alone


def find(conn, question: str, r: Retrieval, embedder: Embedder | None = None, reranker: Reranker | None = None,
         llm=None, run_id: str | None = None, rewrites: list[str] | None = None) -> Found:
    """retrieve(), after rewriting the question when r says so, then the passages widened when r says so (v7g).
    Every caller that finds passages goes through here, so search and answers use the same retrieval (P1-26).
    rewrites: queries stored by an earlier run, used instead of calling the model (evals only, P1-35)."""
    found = _find(conn, question, r, embedder, reranker, llm, run_id, rewrites)
    if r.expand_words:
        from echo.search.expand import expand

        found.hits = expand(conn, found.hits, r.expand_words)
    return found


def _find(conn, question: str, r: Retrieval, embedder, reranker, llm, run_id, rewrites) -> Found:
    if not r.rewrite:
        return Found(hits=retrieve(conn, question, r, embedder, reranker))
    if rewrites is not None:
        return Found(hits=retrieve(conn, question, r, embedder, reranker, extra_queries=rewrites), rewrites=rewrites)
    if llm is None:
        raise ValueError("rewriting the question needs an LLM")
    from echo.search.rewrite import rewrite

    rw = rewrite(llm, question, model=r.rewrite_model, prompt_version=r.rewrite, run_id=run_id)
    hits = retrieve(conn, question, r, embedder, reranker, extra_queries=rw.queries)
    return Found(hits=hits, rewrites=rw.queries, cost_usd=rw.cost_usd, error=rw.error)


def retrieve(conn, question: str, r: Retrieval, embedder: Embedder | None = None,
             reranker: Reranker | None = None, extra_queries: list[str] = ()) -> list[Hit]:
    """The top r.k passages for a question. embedder, reranker: the models r names (loaded by the caller, so a
    run loads them once). With a reranker, the top r.rerank_top candidates are re-ordered by its score against
    the question. extra_queries (rewrites) are searched too, and every list is fused with RRF."""
    if r.reranker and (reranker is None or reranker.name != r.reranker):
        raise ValueError(f"retrieval needs the {r.reranker} reranker")
    n = r.rerank_top if r.reranker else r.k
    hits = _candidates(conn, [question, *extra_queries], r, n, embedder)
    if not r.reranker:
        return hits
    return rerank(rerank_text(question, list(extra_queries), r.rerank_query), hits, reranker, r.k, r.rerank_context)


def rerank_text(question: str, rewrites: list[str], how: str) -> str:
    """What the reranker scores passages against. Without rewrites it is the question, whatever how says."""
    return question if how == "question" or not rewrites else question + "\n" + "\n".join(rewrites)


def passage_for_rerank(h: Hit, with_context: bool) -> str:
    return f"{h.chunk.context}\n{h.chunk.text}" if with_context and h.chunk.context else h.chunk.text


def rerank(question: str, hits: list[Hit], reranker: Reranker, k: int, with_context: bool = False) -> list[Hit]:
    """Sort by the reranker's score (ties keep the earlier rank), keep k. rank and score become the new ones.
    with_context: the reranker reads each chunk's search-only context before its text (v7e)."""
    scores = reranker.score(question, [passage_for_rerank(h, with_context) for h in hits])
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))[:k]
    return [hits[i].model_copy(update={"rank": n + 1, "score": scores[i]}) for n, i in enumerate(order)]


def _candidates(conn, queries: list[str], r: Retrieval, n: int, embedder: Embedder | None) -> list[Hit]:
    """One query searched one way: that search's top n. Otherwise each query gives a full-text and/or a vector
    list of r.candidates (n for a single list), and all lists are fused with RRF; the top n are kept."""
    single = len(queries) == 1
    if r.method == "fts" and single:
        return fts.search(conn, queries[0], k=n, chunker=r.chunker)
    lists: list[list[Hit]] = []
    if r.method != "fts":
        if embedder is None or embedder.name != r.embedder:
            raise ValueError(f"{r.method} retrieval needs the {r.embedder} embedder")
        vecs = embedder.embed(queries)
        if r.method == "vector" and single:
            return vector.search(conn, vecs[0], embedder=r.embedder, k=n, chunker=r.chunker)
    per = r.candidates if r.method == "hybrid" else n
    for i, q in enumerate(queries):
        if r.method in ("fts", "hybrid"):
            lists.append(fts.search(conn, q, k=per, chunker=r.chunker))
        if r.method in ("vector", "hybrid"):
            lists.append(vector.search(conn, vecs[i], embedder=r.embedder, k=per, chunker=r.chunker))
    by_id = {h.chunk.id: h for hits in reversed(lists) for h in hits}
    fused = rrf([[h.chunk.id for h in hits] for hits in lists], k=r.rrf_k)[:n]
    return [by_id[cid].model_copy(update={"rank": i + 1, "score": s}) for i, (cid, s) in enumerate(fused)]
