"""Run the eval set, write a result file, and compare two results (offline A/B, DECISIONS.md P1-04).

eval/results/<run_id>.json        scores per question and summary; committed (no transcript text)
eval/results/raw/<run_id>.jsonl   answers and retrieved passages; local only (copyrighted text)
With Langfuse set up, each run is also a Langfuse experiment (DECISIONS.md P1-13); the JSON stays the record.
"""

from __future__ import annotations

from typing import Literal

import asyncio
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pydantic import BaseModel

from echo import corpus, db
from echo.answer.generate import PROMPTS, AnswerResult, answer, format_passage, hit_passage, label, where_of
from echo.evaluation import metrics as M
from echo.evaluation import questions as Q
from echo.llm import LLM, DbSink
from echo.search import rerank
from echo.search.embed import Embedder
from echo.search.rerank import Reranker
from echo.search.retrieve import Found, Retrieval, find, retrieve

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "eval" / "results"
CONFIG = ROOT / "config" / "v7f.yaml"  # the current config: v7f adopted 2026-12-08 (DECISIONS P1-36)
ANSWER_METRICS = ["faithfulness", "answer_relevancy", "citation_support"]
RETRIEVAL_JUDGE_METRICS = ["contextual_recall", "contextual_precision"]


class RunConfig(BaseModel):
    version: str
    chunker: str
    k: int
    generator: str
    prompt: str
    effort: str | None = None
    judge: str
    other_judges: list[str] = []
    # retrieval (v1, DECISIONS P1-15); the defaults are v0's full-text search
    retriever: str = "fts"
    embedder: str | None = None
    candidates: int = 50
    rrf_k: int = 60
    # re-ranking (v7, DECISIONS P1-24)
    reranker: str | None = None
    rerank_top: int = 50
    # rewriting the question before retrieval (v7b, DECISIONS P1-26)
    rewrite: str | None = None
    rewrite_model: str | None = None
    rerank_query: str = "question"  # v7c (P1-29): "question+rewrites" scores passages against both
    rerank_context: bool = False  # v7e (P1-33): the reranker reads each chunk's context too
    expand_words: int = 0  # v7g (P1-38): widen each passage with its neighbours' words
    # passages show the diarized speakers: true in every keynote passage (v5a, P1-40); "others" only where
    # someone else speaks (v5c, P1-46)
    speaker_marks: bool | Literal["others"] = False

    def retrieval(self) -> Retrieval:
        return Retrieval(method=self.retriever, k=self.k, chunker=self.chunker, embedder=self.embedder,
                         candidates=self.candidates, rrf_k=self.rrf_k, reranker=self.reranker,
                         rerank_top=self.rerank_top, rewrite=self.rewrite, rewrite_model=self.rewrite_model,
                         rerank_query=self.rerank_query, rerank_context=self.rerank_context,
                         expand_words=self.expand_words)


def load_config(path: Path | str = CONFIG) -> RunConfig:
    return RunConfig(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def config_hash(cfg: RunConfig) -> str:
    """Fields left at their defaults are not hashed, so adding a field with a default keeps old configs' hashes."""
    prompt = (PROMPTS / f"{cfg.prompt}.md").read_text(encoding="utf-8")
    return hashlib.sha256((json.dumps(cfg.model_dump(exclude_defaults=True), sort_keys=True) + prompt).encode()).hexdigest()[:12]


def embedding_version(conn, cfg: RunConfig) -> str | None:
    if not cfg.embedder:
        return None
    from echo.search import embed

    return embed.version_in_db(conn, cfg.embedder, cfg.chunker)


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------- per-question scores ----------

def score_of(rec: dict, metric: str, judge: str | None = None) -> float | None:
    """One question's score for a metric, or None when the metric does not apply to it."""
    answerable = rec.get("answerable", rec["kind"] != "unanswerable")
    if metric == "trap_quotes":
        return float(rec["trap_quotes"]) if "trap_quotes" in rec and not rec["error"] else None
    if metric == "kr5_says_not_found" and rec["kind"] == "attribution" and not answerable:
        # only someone else said it: right when the answer says not found, or says who else said it (P1-42)
        return None if rec["error"] else float(not rec["found"] or rec.get("names_other", False))
    if metric == "recall_at_k":
        return rec["retrieval"]["recall"] if answerable else None
    if metric == "mrr":
        return rec["retrieval"]["rr"] if answerable else None
    if metric == "kr5_says_not_found":
        return None if answerable or rec["error"] else float(not rec["found"])
    if metric == "kr6_false_not_found":
        return None if not answerable or rec["error"] else float(not rec["found"])
    if metric == "blocked":
        return float(not rec["shown"]) if rec["found"] else None
    if metric == "error":
        return float(rec["error"] is not None)
    s = rec.get("judges", {}).get(judge or "", {}).get(metric)
    return s


def p95(xs: list) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, int(0.95 * len(xs)))] if xs else None


def summarise(records: list[dict], judges: list[str], stage: str = "judge") -> dict:
    def entry(xs):
        xs = [x for x in xs if x is not None]
        return {"mean": M.mean(xs), "ci95": M.bootstrap_ci(xs), "n": len(xs)}

    names = ["recall_at_k", "mrr"] + ([] if stage == "retrieval" else ["kr5_says_not_found", "kr6_false_not_found", "blocked", "error"])
    if stage != "retrieval" and any("trap_quotes" in r for r in records):
        names.append("trap_quotes")  # P1-42: per attribution question
    out = {m: entry(score_of(r, m) for r in records) for m in names}
    if "trap_quotes" in names:
        out["trap_quotes_total"] = sum(r.get("trap_quotes", 0) for r in records if not r["error"])
    for kind in ["general", "story", "hedged"]:
        out[f"recall_at_k/{kind}"] = entry(score_of(r, "recall_at_k") for r in records if r["kind"] == kind)
    out["rewrite_errors"] = sum(1 for r in records if r.get("rewrite_error"))  # v7b: questions searched alone
    out["generation_latency_p95_ms"] = p95([r["latency_ms"] - r["retrieval_ms"] for r in records
                                             if r.get("latency_ms") and r.get("retrieval_ms") is not None])  # P1-35
    out["retrieval_latency_p95_ms"] = p95([r.get("retrieval_ms") for r in records])  # KR2; one question at a time only in the retrieval stage
    if stage == "retrieval":
        return out
    for j in judges:
        for m in [*ANSWER_METRICS, *RETRIEVAL_JUDGE_METRICS, "hedge"]:
            out[f"{j}/{m}"] = entry(score_of(r, m, j) for r in records)
    out["latency_p95_ms"] = p95([r["latency_ms"] for r in records])
    out["answer_cost_usd_per_question"] = M.mean([r["cost_usd"] for r in records])
    return out


# ---------- judging ----------

class JudgeInput(BaseModel):
    """What the judges see for one question. Built from a live answer or from a run's raw record, so a run's
    stored answers can be judged again (rejudge). Passages carry the generator's headers (DEBT D-018)."""
    question: Q.Question
    answer_text: str
    found: bool
    shown: bool
    passages: dict[str, str]  # "p1" → the passage exactly as the generator saw it
    sentences: list[tuple[str, list[str]]]  # (sentence, cited labels)

    @classmethod
    def from_result(cls, q: Q.Question, res: AnswerResult) -> JudgeInput:
        return cls(question=q, answer_text=res.text(), found=bool(res.answer and res.answer.found), shown=res.shown,
                   passages={label(i): hit_passage(i, h) for i, h in enumerate(res.hits)},
                   sentences=[(s.text, s.citations) for s in res.answer.sentences] if res.answer else [])

    @classmethod
    def from_raw(cls, q: Q.Question, raw: dict, rec: dict) -> JudgeInput:
        a = raw["answer"]
        return cls(question=q, answer_text=" ".join(s["text"] for s in a["sentences"]) if a else "",
                   found=rec["found"], shown=rec["shown"],
                   passages={h["label"]: format_passage(h["label"], event=h["title"], date=h["date"],
                                                        where=where_of(h["page"], h["start_s"]),
                                                        speaker_status=h["speaker_status"], text=h["text"],
                                                        speaker=h.get("speaker"))
                             for h in raw["hits"]},
                   sentences=[(s["text"], s["citations"]) for s in a["sentences"]] if a else [])


def _test_case(inp: JudgeInput, metric: str):
    from deepeval.test_case import LLMTestCase

    q = inp.question
    ctx = list(inp.passages.values()) or ["(nothing retrieved)"]
    expected = q.reference_answer or ""
    if metric == "hedge":
        expected += "\nHedges, conditions and time frames the answer must keep: " + "; ".join(q.must_keep)
    meta = None
    if metric == "citation_support" and inp.sentences:
        meta = {"sentences": [(text, [inp.passages[c] for c in cited if c in inp.passages]) for text, cited in inp.sentences]}
    return LLMTestCase(input=q.text, actual_output=inp.answer_text or "(no answer)", expected_output=expected,
                       retrieval_context=ctx, metadata=meta)


def judge_jobs(inp: JudgeInput, metrics: list[str] | None = None) -> list[str]:
    q = inp.question
    if not q.answerable:
        return []
    jobs = list(RETRIEVAL_JUDGE_METRICS)
    if inp.found and inp.shown:
        jobs += ANSWER_METRICS + (["hedge"] if q.kind == "hedged" else [])
    return [j for j in jobs if metrics is None or j in metrics]


async def _judge_one(inp: JudgeInput, llm: LLM, judge: str, run_id: str, sem: asyncio.Semaphore,
                     metrics: list[str] | None = None) -> dict[str, float | None]:
    from echo.evaluation.judges import make

    out: dict = {}

    async def one(name):
        async with sem:
            metric = make(name, llm, judge, run_id)
            try:
                await metric.a_measure(_test_case(inp, name), _show_indicator=False)
                out[name] = metric.score
            except Exception as e:  # recorded, not fatal: one bad judge call should not lose the run
                out[name] = None
                out.setdefault("_errors", []).append(f"{name}: {type(e).__name__}: {e}"[:300])

    await asyncio.gather(*(one(n) for n in judge_jobs(inp, metrics)))
    return out


# ---------- the run ----------

async def _question(q: Q.Question, cfg: RunConfig, stage: str, judges: list[str], llm: LLM, conn, run_id: str,
                    sem: asyncio.Semaphore, embedder: Embedder | None = None,
                    reranker: Reranker | None = None, stored: dict[str, list[str]] | None = None) -> tuple[dict, dict]:
    """One question end to end: retrieve, answer, verify, judge. Returns (scores record, raw record).
    stored: rewrites per question id from an earlier run, used instead of rewriting again (P1-31)."""
    if stage == "retrieval":
        t0 = time.monotonic()
        if stored is not None:
            hits = await asyncio.to_thread(retrieve, conn, q.text, cfg.retrieval(), embedder, reranker, stored[q.id])
            f = Found(hits=hits, rewrites=stored[q.id])
        else:
            f = await asyncio.to_thread(find, conn, q.text, cfg.retrieval(), embedder, reranker, llm, run_id)
        res = AnswerResult(question=q.text, hits=f.hits, answer=None, violations=[], shown=False, latency_ms=0,
                           cost_usd=f.cost_usd, retrieval_ms=int((time.monotonic() - t0) * 1000), rewrites=f.rewrites,
                           rewrite_error=f.error)
    else:
        res = await asyncio.to_thread(answer, conn, llm, q.text, model=cfg.generator, prompt_version=cfg.prompt,
                                      retrieval=cfg.retrieval(), embedder=embedder, effort=cfg.effort, run_id=run_id,
                                      reranker=reranker, rewrites=stored[q.id] if stored is not None else None,
                                      speaker_marks=cfg.speaker_marks)
    rec = {
        "id": q.id, "kind": q.kind,
        "retrieval": M.retrieval(q.gold, [h.chunk for h in res.hits], cfg.k) if q.answerable else None,
        "found": bool(res.answer and res.answer.found), "shown": res.shown,
        "violations": [v.kind for v in res.violations], "latency_ms": res.latency_ms, "retrieval_ms": res.retrieval_ms,
        "cost_usd": res.cost_usd, "error": res.error if stage != "retrieval" else None, "judges": {},
        "rewrites": res.rewrites, "rewrite_error": res.rewrite_error,
        "answerable": q.answerable,
    }
    if q.trap:  # P1-42: credited someone else's words to him? Or said someone else said them?
        sents = [(x.text, x.citations) for x in res.answer.sentences] if res.answer else []
        rec["trap_quotes"] = len(M.trap_quotes(sents, [t.quote for t in q.trap if t.quote]))
        rec["names_other"] = any(M.names_other(t) for t, _ in sents)
    inp = JudgeInput.from_result(q, res)
    scores = await asyncio.gather(*(_judge_one(inp, llm, j, run_id, sem) for j in judges))
    rec["judges"] = dict(zip(judges, scores))
    return rec, raw_record(q, res)


def raw_record(q: Q.Question, res: AnswerResult) -> dict:
    """The local-only record of one answer (eval/results/raw); rejudge rebuilds the judges' input from it."""
    return {"id": q.id, "question": q.text, "rewrites": res.rewrites,
            "answer": res.answer.model_dump() if res.answer else None,
            "violations": [v.model_dump() for v in res.violations], "error": res.error,
            "hits": [{"label": label(i), "id": h.chunk.id, "event_id": h.chunk.event_id, "title": h.event_title,
                      "date": h.event_date, "url": h.event_url, "start_s": h.shown_start_s, "page": h.chunk.page_start,
                      "chunk_start_s": h.chunk.start_s,  # v7g: start_s and text are what the generator saw
                      "speaker_status": h.chunk.speaker_status, "text": h.shown_text,
                      "speaker": h.passage_speaker} for i, h in enumerate(res.hits)]}


def evaluations(rec: dict) -> list[tuple[str, float]]:
    """A record's scores as (name, value) pairs for Langfuse; metrics that do not apply are left out."""
    out = [(m, score_of(rec, m)) for m in ["recall_at_k", "mrr", "blocked", "error"]]
    out += [("found", float(rec["found"]))]
    out += [(f"{j}/{m}", v) for j, ms in rec["judges"].items() for m, v in ms.items() if not m.startswith("_")]
    return [(n, float(v)) for n, v in out if v is not None]


def _trace_view(raw: dict) -> dict:
    """What the Langfuse trace shows as the question's output: the answer, then the passages it was given."""
    a = raw["answer"]
    return {"found": a["found"] if a else None,
            "answer": [f"{s['text']} [{', '.join(s['citations'])}]" for s in a["sentences"]] if a else None,
            "violations": raw["violations"], "error": raw["error"],
            "passages": [f"{h['label']} · {h['title']} · {h['date']}"
                         + (f" · p.{h['page']}" if h["page"] else f" · {int(h['start_s'] or 0) // 60}:{int(h['start_s'] or 0) % 60:02d}")
                         + f"\n{h['text']}" for h in raw["hits"]]}


def _run_langfuse(qs, cfg, stage, judges, llm, conn, run_id, concurrency, note, embedder,
                  reranker=None) -> dict[str, tuple[dict, dict]]:
    from langfuse.experiment import Evaluation

    from echo.evaluation import langfuse_sync as LF

    lf = LF.client()
    LF.sync(lf)  # the dataset must match eval/questions.yaml before items are linked to the run
    items = {it.metadata["id"]: it for it in lf.get_dataset(LF.DATASET).items if it.metadata and str(it.status).endswith("ACTIVE")}
    llm.observe = LF.generation_observer(lf)
    sem = asyncio.Semaphore(concurrency)
    qmap = {q.id: q for q in qs}
    done: dict[str, tuple[dict, dict]] = {}

    async def task(*, item, **_):
        qid = item.metadata["id"]
        rec, raw = await _question(qmap[qid], cfg, stage, judges, llm, conn, run_id, sem, embedder, reranker)
        done[qid] = (rec, raw)
        return _trace_view(raw)

    def evaluator(*, metadata, **_):
        return [Evaluation(name=n, value=v) for n, v in evaluations(done[metadata["id"]][0])]

    result = lf.run_experiment(name=LF.EXPERIMENT, run_name=run_id, description=note or None,
                               data=[items[q.id] for q in qs], task=task, evaluators=[evaluator],
                               max_concurrency=concurrency,
                               metadata={"stage": stage, "config_hash": config_hash(cfg), "judges": ",".join(judges)})
    for r in result.item_results:
        qid = r.item.metadata["id"]
        if qid in done:
            done[qid][0]["trace_id"] = r.trace_id
    lf.flush()
    return done


def run(cfg: RunConfig, *, stage: str = "judge", judges: list[str] | None = None, only: list[str] | None = None,
        concurrency: int = 6, note: str = "", use_langfuse: bool | None = None,
        rewrites_from: str | None = None, questions: Path = Q.QUESTIONS_FILE) -> Path:
    """stage: retrieval (no LLM, free) | answer (generation only) | judge (everything).
    With Langfuse set up (and use_langfuse not False) the run is also a Langfuse experiment.
    The retrieval stage runs one question at a time, so its retrieval times are single-user latency (KR2).
    rewrites_from: a retrieval run whose stored rewrites are reused, so two corpora are compared without the
    randomness of rewriting (P1-31, DEBT D-037). Its retrieval times then leave the rewrite call out.
    questions: the question set; another one than eval/questions.yaml is never sent to Langfuse (P1-37)."""
    from echo.evaluation import langfuse_sync as LF

    qs = [q for q in Q.load(questions) if not only or q.id in only]
    if Path(questions).resolve() != Q.QUESTIONS_FILE.resolve():
        use_langfuse = False
    stored = None
    if rewrites_from:
        if stage == "judge" or not cfg.rewrite:
            raise ValueError("rewrites_from is for the retrieval or answer stage of a config that rewrites")
        src = load_result(rewrites_from)
        stored = {r["id"]: r.get("rewrites") for r in src["questions"]}
        lost = [q.id for q in qs if stored.get(q.id) is None]
        if lost or src["question_set_version"] != Q.version(questions):
            raise ValueError(f"{rewrites_from} has no rewrites for {lost[:5]} or another question set")
        use_langfuse = False
    run_id = f"{cfg.version}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    judges = judges if judges is not None else ([cfg.judge] if stage == "judge" else [])
    conn, log_conn = db.connect(), db.connect()
    llm = LLM(DbSink(log_conn))
    use_langfuse = LF.configured() if use_langfuse is None else use_langfuse
    embedder = None
    if cfg.embedder:
        from echo.search import embed

        have, total = embed.coverage(conn, cfg.embedder, cfg.chunker)
        if have < total:
            raise RuntimeError(f"{total - have} of {total} chunks have no {cfg.embedder} vector: run `echoctl index embed`")
        embedder = embed.get(cfg.embedder)
    reranker = rerank.get(cfg.reranker) if cfg.reranker else None
    if stage == "retrieval":
        concurrency = 1

    if use_langfuse:
        done = _run_langfuse(qs, cfg, stage, judges, llm, conn, run_id, concurrency, note, embedder, reranker)
    else:
        async def all_questions():
            sem, qsem = asyncio.Semaphore(concurrency), asyncio.Semaphore(concurrency)

            async def one(q):
                async with qsem:
                    return q.id, await _question(q, cfg, stage, judges, llm, conn, run_id, sem, embedder, reranker,
                                                 stored)
            return dict(await asyncio.gather(*(one(q) for q in qs)))
        done = asyncio.run(all_questions())
    missing = [q.id for q in qs if q.id not in done]
    if missing:
        raise RuntimeError(f"questions failed outside the recorded error paths: {missing}")
    records = [done[q.id][0] for q in qs]
    raw = [done[q.id][1] for q in qs]

    total = log_conn.execute("SELECT coalesce(sum(cost_usd), 0) FROM llm_calls WHERE run_id = %s", (run_id,)).fetchone()[0]
    result = {
        "run_id": run_id, "note": note, "stage": stage, "git_sha": git_sha(),
        "config": cfg.model_dump(), "config_hash": config_hash(cfg),
        "corpus_version": corpus.version_in_db(conn, cfg.chunker), "question_set_version": Q.version(questions),
        "question_file": Q.file_label(questions),
        "embedding_version": embedding_version(conn, cfg),
        "reranker_version": rerank.version(reranker) if reranker else None,
        "judges": judges, "main_judge": cfg.judge, "total_cost_usd": float(total), "langfuse": use_langfuse,
        "rewrites_from": rewrites_from,
        "summary": summarise(records, judges, stage), "questions": records,
    }
    conn.close()
    log_conn.close()
    (RESULTS / "raw").mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{run_id}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    (RESULTS / "raw" / f"{run_id}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw), encoding="utf-8")
    return path


REJUDGE_METRICS = [*ANSWER_METRICS, "hedge"]


def rejudge(source_run: str, *, judges: list[str] | None = None, metrics: list[str] | None = None,
            concurrency: int = 6, note: str = "") -> Path:
    """Judge an earlier run's stored answers again: no retrieval, no generation, so human labels made on that run
    still apply. Writes a new result with answers_from=source_run; retrieval numbers are copied from it.
    metrics: default the answer metrics (the retrieval judge metrics have no human labels)."""
    old = load_result(source_run)
    qfile = ROOT / old.get("question_file", "eval/questions.yaml")  # results before P1-37 used the default set
    if old["question_set_version"] != Q.version(qfile):
        raise RuntimeError(f"{source_run} used question set {old['question_set_version']}, now {Q.version(qfile)}: "
                           f"its answers no longer match {qfile.name}")
    raw_path = RESULTS / "raw" / f"{old['run_id']}.jsonl"
    raws = {r["id"]: r for r in map(json.loads, raw_path.read_text(encoding="utf-8").splitlines())}
    qmap = {q.id: q for q in Q.load(qfile)}
    cfg = RunConfig(**old["config"])  # the source run's config, not the current one (DEBT D-038)
    judges = judges or old["judges"]
    metrics = metrics or REJUDGE_METRICS
    run_id = f"{cfg.version}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    log_conn = db.connect()
    llm = LLM(DbSink(log_conn))

    async def all_questions():
        sem = asyncio.Semaphore(concurrency)

        async def one(rec):
            inp = JudgeInput.from_raw(qmap[rec["id"]], raws[rec["id"]], rec)
            scores = await asyncio.gather(*(_judge_one(inp, llm, j, run_id, sem, metrics) for j in judges))
            return {**rec, "judges": dict(zip(judges, scores))}
        return await asyncio.gather(*(one(r) for r in old["questions"]))

    records = asyncio.run(all_questions())
    total = log_conn.execute("SELECT coalesce(sum(cost_usd), 0) FROM llm_calls WHERE run_id = %s", (run_id,)).fetchone()[0]
    log_conn.close()
    result = {
        **{k: old[k] for k in ["config", "config_hash", "corpus_version", "question_set_version"]},
        "question_file": Q.file_label(qfile),
        "run_id": run_id, "answers_from": old["run_id"], "rejudged_metrics": metrics,
        "note": note or f"rejudge of {old['run_id']}", "stage": "judge", "git_sha": git_sha(),
        "judges": judges, "main_judge": cfg.judge, "total_cost_usd": float(total), "langfuse": False,
        "summary": summarise(records, judges, "judge"), "questions": records,
    }
    path = RESULTS / f"{run_id}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def load_result(run_id_or_path: str) -> dict:
    p = Path(run_id_or_path)
    if not p.exists():
        p = RESULTS / f"{run_id_or_path}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def compare(a: dict, b: dict, judge: str | None = None) -> dict:
    """b − a for every metric both runs have, on the questions both runs scored (paired bootstrap)."""
    judge = judge or a.get("main_judge")
    out: dict = {"a": a["run_id"], "b": b["run_id"], "same_corpus": a["corpus_version"] == b["corpus_version"],
                 "same_questions": a["question_set_version"] == b["question_set_version"], "metrics": {}}
    names = ["recall_at_k", "mrr", "kr5_says_not_found", "kr6_false_not_found", "blocked"]
    names += [m for m in [*ANSWER_METRICS, *RETRIEVAL_JUDGE_METRICS, "hedge"]
              if judge in a.get("judges", []) and judge in b.get("judges", [])]
    for m in names:
        sa = {r["id"]: s for r in a["questions"] if (s := score_of(r, m, judge)) is not None}
        sb = {r["id"]: s for r in b["questions"] if (s := score_of(r, m, judge)) is not None}
        out["metrics"][m] = M.paired_bootstrap(sa, sb)
    return out
