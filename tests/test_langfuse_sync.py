"""Langfuse glue, against a fake client: what we send, and how labels come back (DECISIONS P1-13)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import yaml

from echo.evaluation import langfuse_sync as LF
from echo.evaluation import questions as Q
from echo.evaluation.run import evaluations

ROOT = Path(__file__).resolve().parents[1]


def page(rows):
    return NS(data=rows, meta=NS(total_pages=1))


class FakeLangfuse:
    def __init__(self, items=(), configs=(), queues=()):
        self.items = list(items)
        self.calls = []
        self._configs, self._queues, self._queue_items, self.scores = list(configs), list(queues), {}, []
        lf = self

        class ScoreConfigs:
            def get(self, page=1, limit=100):
                return globals()["page"](lf._configs)

            def create(self, *, name, data_type, description):
                c = NS(id=f"cfg-{name}", name=name, is_archived=False)
                lf._configs.append(c)
                return c

        class Queues:
            def list_queues(self, page=1, limit=100):
                return globals()["page"](lf._queues)

            def create_queue(self, *, name, description, score_config_ids):
                lf._queues.append(NS(id=f"q-{name}", name=name, configs=score_config_ids))

            def list_queue_items(self, qid, page=1, limit=100):
                return globals()["page"]([NS(object_id=t) for t in lf._queue_items.get(qid, [])])

            def create_queue_item(self, qid, *, object_id, object_type):
                lf._queue_items.setdefault(qid, []).append(object_id)

        class Scores:
            def get_many(self, **kw):
                rows = [s for s in lf.scores if s.queue_id == kw["queue_id"]]
                return NS(data=rows, meta=NS(cursor=None))

        self.api = NS(score_configs=ScoreConfigs(), annotation_queues=Queues(), scores=Scores())

    def get_dataset(self, name):
        if not self.items and not any(c[0] == "create_dataset" for c in self.calls):
            raise RuntimeError("404")
        return NS(items=self.items)

    def create_dataset(self, **kw):
        self.calls.append(("create_dataset", kw))

    def create_dataset_item(self, **kw):
        self.calls.append(("item", kw))

    def create_trace_id(self, seed):
        return f"t-{seed}"

    def flush(self):
        pass


def test_sync_creates_everything_once_and_archives_removed_questions():
    old = NS(id=LF.item_id("zz99"), status="DatasetStatus.ACTIVE", input={"question": "gone"})
    lf = FakeLangfuse(items=[old])
    rep = LF.sync(lf)
    qs = Q.load()
    items = [kw for c, kw in lf.calls if c == "item"]
    assert rep.upserted == len(qs) == 50 and rep.archived == [LF.item_id("zz99")]
    assert items[-1] == {"dataset_name": LF.DATASET, "id": LF.item_id("zz99"), "input": {"question": "gone"}, "status": "ARCHIVED"}
    assert set(rep.new_configs) == set(LF.SCORE_CONFIGS) and set(rep.new_queues) == set(LF.QUEUES)
    rep2 = LF.sync(lf)
    assert rep2.new_configs == [] and rep2.new_queues == []


def test_dataset_item_carries_gold_but_unanswerable_has_no_expected_output():
    qs = {q.id: q for q in Q.load()}
    g = LF.dataset_item(qs["g01"], "v")
    assert g["id"] == "echo-eval-g01" and g["input"] == {"id": "g01", "question": qs["g01"].text}
    assert g["metadata"]["gold"] and g["expected_output"]["reference_answer"]
    u = LF.dataset_item(qs["u01"], "v")
    assert u["expected_output"] is None and u["metadata"]["gold"] == []


def test_enqueue_skips_traces_already_in_the_queue():
    lf = FakeLangfuse()
    LF.sync(lf)
    assert LF.enqueue(lf, LF.QUESTION_QUEUE, ["a", "b"]) == 2
    assert LF.enqueue(lf, LF.QUESTION_QUEUE, ["b", "c"]) == 1


def _score(tid, name, value, minutes, queue="q-question-check", kind="trace"):
    subject = NS(kind=kind, id=tid if kind == "trace" else "obs", trace_id=tid)
    return NS(subject=subject, name=name, value=value, queue_id=queue,
              timestamp=datetime(2026, 12, 6, tzinfo=timezone.utc) + timedelta(minutes=minutes))


def test_question_labels_take_the_latest_answer_and_map_back_to_ids():
    lf = FakeLangfuse()
    LF.sync(lf)
    ver = Q.version()
    t = lambda qid: LF.question_trace_id(lf, qid, ver)  # noqa: E731
    lf.scores = [_score(t("g02"), "question_ok", True, 1), _score(t("g02"), "question_ok", False, 5),
                 _score(t("g02"), "question_comment", "reference answer misses the 2030 caveat", 5),
                 _score(t("h03"), "question_ok", True, 2),
                 _score("t-question-check:OLDVERSION:g02", "question_ok", True, 9)]
    assert LF.question_labels(lf) == {"g02": {"ok": False, "comment": "reference answer misses the 2030 caveat"},
                                      "h03": {"ok": True, "comment": ""}}


def test_judge_labels_use_the_runs_trace_ids_and_the_agreement_format(tmp_path, monkeypatch):
    lf = FakeLangfuse()
    LF.sync(lf)
    result = {"run_id": "r", "questions": [{"id": "g04", "trace_id": "T1"}, {"id": "h01", "trace_id": "T2"}]}
    q = "q-judge-validation"
    lf.scores = [_score("T1", "human_faithfulness", True, 1, q), _score("T1", "human_citation_support", False, 1, q),
                 _score("T2", "human_hedge", True, 1, q, kind="observation"), _score("T2", "human_comment", "ok", 1, q)]
    labels = LF.judge_labels(lf, result)
    assert labels == {"g04": {"faithfulness": True, "citation_support": False}, "h01": {"hedge": True, "comment": "ok"}}
    monkeypatch.setattr(LF, "LABELS", tmp_path)
    p = LF.write_labels("r", labels)
    assert yaml.safe_load(p.read_text()) == labels


def test_run_scores_sent_to_langfuse_leave_out_what_does_not_apply():
    rec = {"id": "u01", "kind": "unanswerable", "retrieval": None, "found": False, "shown": True, "error": None,
           "judges": {"anthropic:x": {"faithfulness": 0.9, "hedge": None, "_errors": ["e"]}}}
    assert evaluations(rec) == [("error", 0.0), ("found", 0.0), ("anthropic:x/faithfulness", 0.9)]


def test_langfuse_compose_is_local_only_pinned_and_quiet():
    c = yaml.safe_load((ROOT / "infra" / "langfuse" / "docker-compose.yml").read_text())
    svcs = c["services"]
    assert "langfuse-ai-gateway" not in svcs
    for name, s in svcs.items():
        for p in s.get("ports", []):
            assert str(p).startswith("127.0.0.1:"), (name, p)
    assert svcs["langfuse-web"]["image"].endswith(":4.94.0") and svcs["langfuse-worker"]["image"].endswith(":4.94.0")
    assert svcs["langfuse-worker"]["environment"]["TELEMETRY_ENABLED"] == "false"
    text = (ROOT / "infra" / "langfuse" / "docker-compose.yml").read_text()
    assert "mysecret" not in text and "miniosecret" not in text and "postgres:postgres@" not in text
