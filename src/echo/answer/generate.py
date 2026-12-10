"""Answer a question from retrieved chunks, then check the answer with code (verify.py)."""

from __future__ import annotations

import time
from pathlib import Path

from pydantic import BaseModel

from echo.answer.verify import Violation, verify
from echo.llm import LLM
from echo.search.embed import Embedder
from echo.search.fts import Hit
from echo.search.rerank import Reranker
from echo.search.retrieve import Retrieval, find

PROMPTS = Path(__file__).parent / "prompts"


class AnswerSentence(BaseModel):
    text: str
    citations: list[str]  # passage labels: p1, p2, ...


class Answer(BaseModel):
    found: bool
    sentences: list[AnswerSentence]


class AnswerResult(BaseModel):
    question: str
    hits: list[Hit]
    answer: Answer | None
    violations: list[Violation]
    shown: bool  # False when verification failed: the answer is not shown (O3 KR1)
    latency_ms: int
    cost_usd: float
    error: str | None = None
    retrieval_ms: int | None = None  # finding the passages (rewriting included), without generation (KR2)
    rewrites: list[str] = []  # the queries the question was rewritten into (v7b)
    rewrite_error: str | None = None  # rewriting failed: the question was searched alone

    def chunk_for(self, label: str) -> Hit | None:
        i = int(label[1:]) - 1 if label[:1] == "p" and label[1:].isdigit() else -1
        return self.hits[i] if 0 <= i < len(self.hits) else None

    def text(self) -> str:
        if not self.answer:
            return ""
        return " ".join(s.text for s in self.answer.sentences)


def system_prompt(version: str) -> str:
    return (PROMPTS / f"{version}.md").read_text(encoding="utf-8")


def label(i: int) -> str:
    return f"p{i + 1}"


def where_of(page_start: int | None, start_s: float | None) -> str:
    if page_start:
        return f"page {page_start}"
    return f"at {int(start_s // 60)}:{int(start_s % 60):02d}" if start_s is not None else ""


def format_passage(label: str, *, event: str, date: str, where: str, speaker_status: str, text: str,
                   speaker: str | None = None) -> str:
    """One passage exactly as the generator sees it. The judges get the same string (DEBT D-018).
    speaker: the header's speaker when diarization set it (v5a); otherwise it follows speaker_status."""
    speaker = speaker or "Jensen Huang" + (" (assumed from keynote captions, not verified)" if speaker_status == "assumed" else "")
    return f'<passage id="{label}" event="{event}" date="{date}" where="{where}" speaker="{speaker}">\n{text}\n</passage>'


def hit_passage(i: int, h: Hit) -> str:
    c = h.chunk
    return format_passage(label(i), event=h.event_title, date=h.event_date, where=where_of(c.page_start, h.shown_start_s),
                          speaker_status=c.speaker_status, text=h.shown_text, speaker=h.passage_speaker)


# v5a (P1-40): what the header says and how a change of speaker is marked inside a passage
SPEAKER_HEADER = {"jensen": "Jensen Huang (voice-matched)", "other": "another speaker, not Jensen Huang",
                  "mixed": "Jensen Huang and another speaker (each part is marked)"}
SPEAKER_MARK = {"jensen-huang": "[Jensen Huang:]", "other": "[another speaker:]"}
# v5c (P1-46): only passages where someone else speaks change; the prompt stays answer_v2, so the header says
# what the marks mean
SPEAKER_HEADER_OTHERS = {"jensen": "Jensen Huang (voice-matched)",  # panels and conferences only (v5b, P1-48)
                         "other": "another speaker, not Jensen Huang",
                         "mixed": "Jensen Huang and another speaker: words after [another speaker:] are not his, "
                                  "words after [Jensen Huang:] are his"}


def with_speakers(h: Hit, only_others: bool = False) -> Hit:
    """The hit with its diarized speakers shown: the header names them; a passage with both gets a mark where
    each part starts. Chunks without speakers (PDFs, or not diarized) are returned as they are.
    only_others (v5c): passages that are all his are returned as they are too, so they read as in v7f; except
    in panels and conferences (v5b), where "assumed from keynote captions" would be wrong: he was found by voice."""
    from echo.corpus import DIARIZED_KINDS
    from echo.text.speakers import status

    st = status(h.chunk.speakers)
    if st is None or (only_others and st == "jensen" and h.event_kind not in DIARIZED_KINDS):
        return h
    update: dict = {"passage_speaker": (SPEAKER_HEADER_OTHERS if only_others else SPEAKER_HEADER)[st]}
    if st == "mixed":
        if h.passage is not None:
            raise ValueError("speaker marks need the chunk's own words: not with widened passages (expand_words)")
        w = h.shown_text.split()
        starts = dict(h.chunk.speakers)
        update["passage"] = " ".join(x for i, word in enumerate(w)
                                     for x in ([SPEAKER_MARK[starts[i]]] if i in starts else []) + [word])
        update["passage_start_s"] = h.shown_start_s
    return h.model_copy(update=update)


def passages(hits: list[Hit]) -> str:
    return "\n\n".join(hit_passage(i, h) for i, h in enumerate(hits))


def answer(conn, llm: LLM, question: str, *, model: str, prompt_version: str = "answer_v1",
           retrieval: Retrieval | None = None, embedder: Embedder | None = None, effort: str | None = "low",
           run_id: str | None = None, reranker: Reranker | None = None,
           rewrites: list[str] | None = None, speaker_marks: bool | str = False) -> AnswerResult:
    """retrieval: how passages are found (default: v0 full-text, top 10). embedder, reranker: the models it names.
    rewrites: stored rewrites to search with instead of rewriting again (evals, P1-35).
    speaker_marks: show diarized speakers in the passages: True in every keynote passage (v5a, P1-40);
    "others" only where someone else speaks (v5c, P1-46)."""
    t0 = time.monotonic()
    found = find(conn, question, retrieval or Retrieval(), embedder, reranker, llm=llm, run_id=run_id, rewrites=rewrites)
    hits, rewrites, rw_error = found.hits, found.rewrites, found.error
    if speaker_marks:
        hits = [with_speakers(h, only_others=speaker_marks == "others") for h in hits]
    retrieval_ms = int((time.monotonic() - t0) * 1000)
    if not hits:  # nothing to answer from: no model call
        empty = Answer(found=False, sentences=[AnswerSentence(text="No passage matched the question.", citations=[])])
        return AnswerResult(question=question, hits=[], answer=empty, violations=[], shown=True,
                            latency_ms=int((time.monotonic() - t0) * 1000), cost_usd=found.cost_usd,
                            retrieval_ms=retrieval_ms, rewrites=rewrites, rewrite_error=rw_error)
    user = f"<passages>\n{passages(hits)}\n</passages>\n\nQuestion: {question}"
    cost = found.cost_usd
    try:
        c = llm.call(purpose="answer", model=model, prompt_version=prompt_version, system=system_prompt(prompt_version),
                     messages=[{"role": "user", "content": user}], schema=Answer, effort=effort, run_id=run_id)
        ans, cost, err = c.output, cost + c.cost_usd, None
    except Exception as e:  # logged in llm_calls already; the eval counts it as a failed answer
        ans, err = None, f"{type(e).__name__}: {e}"
    violations = verify(ans, {label(i): h.shown_text for i, h in enumerate(hits)}) if ans else []
    return AnswerResult(question=question, hits=hits, answer=ans, violations=violations, shown=ans is not None and not violations,
                        latency_ms=int((time.monotonic() - t0) * 1000), cost_usd=cost, error=err, retrieval_ms=retrieval_ms,
                        rewrites=rewrites, rewrite_error=rw_error)
