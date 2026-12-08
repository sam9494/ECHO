"""Which passages an answer is built from: full-text (v0), vector, or both fused with RRF (DECISIONS.md P1-15),
optionally re-ranked (v7, P1-24)."""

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

    @model_validator(mode="after")
    def _needs_embedder(self) -> Retrieval:
        if self.method != "fts" and not self.embedder:
            raise ValueError(f"{self.method} retrieval needs an embedder")
        if self.reranker and self.rerank_top < self.k:
            raise ValueError("rerank_top must be at least k")
        return self


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(id) = sum over rankings of 1 / (k + rank), rank counted from 1.
    Only ranks are used, so scores on different scales (ts_rank, cosine) need no normalising. Ties break by id."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for i, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + i + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def retrieve(conn, question: str, r: Retrieval, embedder: Embedder | None = None,
             reranker: Reranker | None = None) -> list[Hit]:
    """The top r.k passages for a question. embedder, reranker: the models r names (loaded by the caller, so a
    run loads them once). With a reranker, the top r.rerank_top candidates are re-ordered by its score."""
    if r.reranker and (reranker is None or reranker.name != r.reranker):
        raise ValueError(f"retrieval needs the {r.reranker} reranker")
    n = r.rerank_top if r.reranker else r.k
    hits = _candidates(conn, question, r, n, embedder)
    return rerank(question, hits, reranker, r.k) if r.reranker else hits


def rerank(question: str, hits: list[Hit], reranker: Reranker, k: int) -> list[Hit]:
    """Sort by the reranker's score (ties keep the earlier rank), keep k. rank and score become the new ones."""
    scores = reranker.score(question, [h.chunk.text for h in hits])
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))[:k]
    return [hits[i].model_copy(update={"rank": n + 1, "score": scores[i]}) for n, i in enumerate(order)]


def _candidates(conn, question: str, r: Retrieval, n: int, embedder: Embedder | None) -> list[Hit]:
    if r.method == "fts":
        return fts.search(conn, question, k=n, chunker=r.chunker)
    if embedder is None or embedder.name != r.embedder:
        raise ValueError(f"{r.method} retrieval needs the {r.embedder} embedder")
    qvec = embedder.embed([question])[0]
    if r.method == "vector":
        return vector.search(conn, qvec, embedder=r.embedder, k=n, chunker=r.chunker)
    lists = [fts.search(conn, question, k=r.candidates, chunker=r.chunker),
             vector.search(conn, qvec, embedder=r.embedder, k=r.candidates, chunker=r.chunker)]
    by_id = {h.chunk.id: h for hits in reversed(lists) for h in hits}
    fused = rrf([[h.chunk.id for h in hits] for hits in lists], k=r.rrf_k)[:n]
    return [by_id[cid].model_copy(update={"rank": i + 1, "score": s}) for i, (cid, s) in enumerate(fused)]
