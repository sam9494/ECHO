"""Rewriting a question into search queries before retrieval (v7b, DECISIONS.md P1-26).

Evaluation questions often describe a thing in other words than he used ("software named after an old
electrical machine" for Dynamo), and then neither full-text search nor the vectors find the passage. Haiku
rewrites the question into queries in his words; retrieve() searches with the question and the queries together,
and the reranker still scores passages against the original question.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from echo.llm import LLM

PROMPTS = Path(__file__).parent.parent / "answer" / "prompts"
N_QUERIES = 3


class Rewrites(BaseModel):
    queries: list[str]  # search queries in the words he would use; never an answer


class Rewritten(BaseModel):
    queries: list[str]  # at most N_QUERIES; empty when rewriting failed
    cost_usd: float = 0.0
    error: str | None = None


def rewrite(llm: LLM, question: str, *, model: str, prompt_version: str = "rewrite_v1",
            run_id: str | None = None) -> Rewritten:
    """Never raises: on failure the question is searched alone and the error is kept."""
    system = (PROMPTS / f"{prompt_version}.md").read_text(encoding="utf-8")
    try:
        c = llm.call(purpose="rewrite", model=model, prompt_version=prompt_version, system=system,
                     messages=[{"role": "user", "content": f"Question: {question}"}], schema=Rewrites,
                     max_tokens=400, effort="low", run_id=run_id)
    except Exception as e:  # logged in llm_calls already
        return Rewritten(queries=[], error=f"{type(e).__name__}: {e}")
    seen, out = {question.strip().casefold()}, []
    for q in c.output.queries:
        q = q.strip()
        if q and q.casefold() not in seen:
            seen.add(q.casefold())
            out.append(q)
    return Rewritten(queries=out[:N_QUERIES], cost_usd=c.cost_usd)
