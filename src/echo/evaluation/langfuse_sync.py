"""Langfuse as the place to look at and label eval work (DECISIONS.md P1-13).

Langfuse holds: the question set as a dataset, every eval run as an experiment (one trace per question,
with the LLM calls under it), and two annotation queues where the human labels questions and answers.
git stays the record: labels are pulled back out of Langfuse into eval/labels/*.yaml, and that is what
the kappa calculation and CI read. Nothing here runs unless LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY
are set; Langfuse is a local service (infra/langfuse), so the traces' transcript text stays on this machine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from echo.evaluation import questions as Q
from echo.evaluation.label import CRITERIA, LABELS

DATASET = "echo-eval"
EXPERIMENT = "echo-eval"
QUESTION_QUEUE = "question-check"
JUDGE_QUEUE = "judge-validation"

# name → (data type, description). Configs cannot be changed once created in Langfuse, only archived:
# change a description here and give the config a new name.
SCORE_CONFIGS: dict[str, tuple[str, str]] = {
    "question_ok": ("BOOLEAN", "題目、參考答案、正確答案位置都沒問題"),
    "question_comment": ("TEXT", "要修改的話，寫哪裡錯、應該是什麼"),
    **{f"human_{m}": ("BOOLEAN", text) for m, text in CRITERIA.items()},
    "human_comment": ("TEXT", "Optional note on this answer"),
}
QUEUES = {
    QUESTION_QUEUE: ("Check eval questions before a full run", ["question_ok", "question_comment"]),
    JUDGE_QUEUE: ("Human labels for judge validation (DECISIONS P1-11)", [f"human_{m}" for m in CRITERIA] + ["human_comment"]),
}

CHECKLIST = {
    "general": ["題目有沒有直接照抄原文的字？（應該是改寫過的說法）", "參考答案和原文一致嗎？有沒有多講、講錯、漏掉重點？", "原文真的回答了這個題目嗎？"],
    "story": ["題目有沒有直接照抄原文的字？", "參考答案有沒有把故事講對？", "原文真的是這個故事嗎？"],
    "hedged": ["參考答案有沒有保留他的語氣和條件？", "「必須保留」的字真的是原文的意思嗎？有沒有漏掉該保留的？", "原文真的回答了這個題目嗎？"],
    "unanswerable": ["這題看起來像他會被問、也可能回答的題目嗎？（太離譜就沒有測試價值）",
                     "就你所知，他在這 19 場活動（13 場主題演講、6 場法說會）裡其實有講過這件事嗎？"],
}


def configured() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def client():
    from langfuse import Langfuse
    from langfuse.span_filter import is_langfuse_span

    if not configured():
        raise RuntimeError("Langfuse is not set up: put LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env (see README)")
    # only our own observations: the Anthropic SDK also emits OpenTelemetry spans, which would count each call twice
    lf = Langfuse(should_export_span=is_langfuse_span)  # LANGFUSE_BASE_URL etc. from .env
    if not lf.auth_check():
        raise RuntimeError("Langfuse rejected the keys, or is not running (infra/langfuse)")
    return lf


def _pages(fetch):
    """All rows of a page-numbered Langfuse list endpoint."""
    page, out = 1, []
    while True:
        r = fetch(page=page, limit=100)
        out += r.data
        if page >= r.meta.total_pages:
            return out
        page += 1


# ---------- question set → dataset ----------

def item_id(qid: str) -> str:
    return f"{DATASET}-{qid}"


def dataset_item(q: Q.Question, qset_version: str) -> dict[str, Any]:
    return {
        "id": item_id(q.id),
        "input": {"id": q.id, "question": q.text},  # id first: the queue page titles a trace only by its hex id
        "expected_output": {"reference_answer": q.reference_answer, "must_keep": q.must_keep} if q.answerable else None,
        "metadata": {"id": q.id, "kind": q.kind, "question_set_version": qset_version, "note": q.note,
                     "gold": [g.model_dump(exclude_none=True) for g in q.gold]},
    }


@dataclass
class SyncReport:
    created_dataset: bool = False
    upserted: int = 0
    archived: list[str] = field(default_factory=list)
    new_configs: list[str] = field(default_factory=list)
    new_queues: list[str] = field(default_factory=list)


def sync(lf, questions: list[Q.Question] | None = None) -> SyncReport:
    """Make Langfuse match eval/questions.yaml: dataset items upserted by id, removed ones archived;
    score configs and queues created when missing. Safe to run again."""
    questions = questions if questions is not None else Q.load()
    rep = SyncReport()
    try:
        existing = lf.get_dataset(DATASET).items
    except Exception:
        lf.create_dataset(name=DATASET, description="ECHO eval questions (eval/questions.yaml is the source)")
        rep.created_dataset, existing = True, []
    ver = Q.version()
    for q in questions:
        lf.create_dataset_item(dataset_name=DATASET, **dataset_item(q, ver))
        rep.upserted += 1
    keep = {item_id(q.id) for q in questions}
    for it in existing:
        if it.id not in keep and str(it.status).endswith("ACTIVE"):
            lf.create_dataset_item(dataset_name=DATASET, id=it.id, input=it.input, status="ARCHIVED")
            rep.archived.append(it.id)

    configs = {c.name: c.id for c in _pages(lf.api.score_configs.get) if not c.is_archived}
    for name, (dtype, desc) in SCORE_CONFIGS.items():
        if name not in configs:
            configs[name] = lf.api.score_configs.create(name=name, data_type=dtype, description=desc).id
            rep.new_configs.append(name)
    queues = {x.name for x in _pages(lf.api.annotation_queues.list_queues)}
    for name, (desc, names) in QUEUES.items():
        if name not in queues:
            lf.api.annotation_queues.create_queue(name=name, description=desc, score_config_ids=[configs[n] for n in names])
            rep.new_queues.append(name)
    lf.flush()
    return rep


def queue_id(lf, name: str) -> str:
    for x in _pages(lf.api.annotation_queues.list_queues):
        if x.name == name:
            return x.id
    raise RuntimeError(f"no annotation queue {name!r}: run `echoctl eval sync` first")


def enqueue(lf, queue: str, trace_ids: list[str]) -> int:
    """Add traces to a queue, skipping ones already in it. Returns how many were added."""
    qid = queue_id(lf, queue)
    have = {it.object_id for it in _pages(lambda **kw: lf.api.annotation_queues.list_queue_items(qid, **kw))}
    new = [t for t in trace_ids if t not in have]
    for t in new:
        lf.api.annotation_queues.create_queue_item(qid, object_id=t, object_type="TRACE")
    return len(new)


# ---------- question check ----------

def question_trace_id(lf, qid: str, qset_version: str) -> str:
    # deterministic, so labels can be mapped back to questions without storing anything
    return lf.create_trace_id(seed=f"{QUESTION_QUEUE}:{qset_version}:{qid}")


def gold_text(q: Q.Question, turns, meta: dict[str, tuple[str, str, str]]) -> str:
    """Markdown with the transcript around each gold span (the span itself in bold) and a link to the source."""
    from echo.answer.verify import find, words

    parts = []
    for n, g in enumerate(q.gold, 1):
        title, date, url = meta[g.event_id]
        mine = [t for t in turns if t.event_id == g.event_id and t.speaker_id == "jensen-huang"]
        if g.start_s is not None:
            m, s = divmod(int(g.start_s), 60)
            where, link = f"{m}:{s:02d}", (f"{url}&t={int(g.start_s)}s" if "youtube" in url else url)
            toks = [tk for t in mine for tk in t.tokens if g.start_s - 8 <= tk.t_s <= g.end_s + 8]
            body = " ".join(f"**{tk.text}**" if g.start_s <= tk.t_s <= g.end_s else tk.text for tk in toks)
        else:
            where, link, body = f"PDF p.{g.page}", f"{url}#page={g.page}", "(quote not found in the parsed transcript)"
            qw = words(g.quote or "")
            for t in mine:
                flat = [(w[0] if (w := words(tk.text)) else "") for tk in t.tokens]
                i = find(qw, flat)
                if i >= 0:
                    a, b = max(0, i - 60), min(len(t.tokens), i + len(qw) + 80)
                    txt = lambda xs: " ".join(tk.text for tk in xs)  # noqa: E731
                    body = f"{txt(t.tokens[a:i])} **{txt(t.tokens[i:i + len(qw)])}** {txt(t.tokens[i + len(qw):b])}"
                    break
        parts.append(f"### Source {n}: {title} · {date} · {where}\n[open the source]({link})\n\n{body.replace('** **', ' ')}")
    return "\n\n".join(parts) or "(no gold span: this question should have no answer)"


def send_question_check(lf, ids: list[str], data_dir: Path) -> int:
    """One trace per question (question, reference answer, the transcript at the gold span), queued for checking."""
    from echo import corpus

    qs = {q.id: q for q in Q.load()}
    unknown = [i for i in ids if i not in qs]
    if unknown:
        raise ValueError(f"unknown question ids: {unknown}")
    events, turns, _ = corpus.build(data_dir)
    meta = {e.id: (e.title, str(e.date), url) for e, url in events}
    ver, tids = Q.version(), []
    for qid in ids:
        q = qs[qid]
        tid = question_trace_id(lf, qid, ver)
        inp = {"id": qid, "kind": q.kind, "question": q.text, "checklist": CHECKLIST[q.kind]}
        if q.answerable:
            inp |= {"reference_answer": q.reference_answer, "must_keep": q.must_keep or None}
        else:
            inp["note"] = q.note
        with lf.start_as_current_observation(trace_context={"trace_id": tid}, name=f"question-check {qid}", input=inp,
                                             output=gold_text(q, turns, meta),
                                             metadata={"id": qid, "question_set_version": ver}):
            pass
        tids.append(tid)
    lf.flush()
    return enqueue(lf, QUESTION_QUEUE, tids)


def send_judge_review(lf, result: dict, ids: list[str]) -> int:
    traces = {r["id"]: r.get("trace_id") for r in result["questions"]}
    missing = [i for i in ids if not traces.get(i)]
    if missing:
        raise RuntimeError(f"{result['run_id']} has no Langfuse trace for {missing}: it was run without Langfuse")
    return enqueue(lf, JUDGE_QUEUE, [traces[i] for i in ids])


# ---------- labels back out ----------

def annotations(lf, queue: str) -> dict[str, dict[str, Any]]:
    """trace id → {score name: value}, human scores made in this queue; the latest one wins."""
    qid, rows, cursor = queue_id(lf, queue), [], None
    while True:
        r = lf.api.scores.get_many(queue_id=qid, source="ANNOTATION", fields="subject", limit=100, cursor=cursor)
        rows += r.data
        cursor = r.meta.cursor
        if not cursor:
            break
    return latest(rows)


def latest(rows) -> dict[str, dict[str, Any]]:
    best: dict[tuple[str, str], tuple[datetime, Any]] = {}
    for s in rows:
        if s.subject is None or s.subject.kind not in ("trace", "observation"):
            continue
        tid = s.subject.id if s.subject.kind == "trace" else s.subject.trace_id
        key = (tid, s.name)
        if key not in best or s.timestamp > best[key][0]:
            best[key] = (s.timestamp, s.value)
    out: dict[str, dict[str, Any]] = {}
    for (tid, name), (_, v) in best.items():
        out.setdefault(tid, {})[name] = v
    return out


def question_labels(lf) -> dict[str, dict[str, Any]]:
    ver = Q.version()
    by_trace = {question_trace_id(lf, q.id, ver): q.id for q in Q.load()}
    out = {}
    for tid, s in annotations(lf, QUESTION_QUEUE).items():
        if tid in by_trace:  # labels made on an older question set version are left out
            out[by_trace[tid]] = {"ok": bool(s["question_ok"]) if "question_ok" in s else None,
                                  "comment": s.get("question_comment") or ""}
    return dict(sorted(out.items()))


def judge_labels(lf, result: dict) -> dict[str, dict[str, Any]]:
    by_trace = {r["trace_id"]: r["id"] for r in result["questions"] if r.get("trace_id")}
    out = {}
    for tid, s in annotations(lf, JUDGE_QUEUE).items():
        if tid in by_trace:
            lab = {m: bool(s[f"human_{m}"]) for m in CRITERIA if f"human_{m}" in s}
            if s.get("human_comment"):
                lab["comment"] = s["human_comment"]
            out[by_trace[tid]] = lab
    return dict(sorted(out.items()))


def write_labels(name: str, labels: dict) -> Path:
    LABELS.mkdir(parents=True, exist_ok=True)
    p = LABELS / f"{name}.yaml"
    p.write_text(yaml.safe_dump(labels, allow_unicode=True, sort_keys=True), encoding="utf-8")
    return p


# ---------- LLM calls as generations under the current trace ----------

def generation_observer(lf):
    """For echo.llm.LLM(observe=...): each call becomes a generation under whatever trace is current."""
    def observe(*, purpose: str, model: str, input: dict, params: dict):
        return lf.start_as_current_observation(as_type="generation", name=purpose, model=model, input=input,
                                               model_parameters=params)
    return observe
