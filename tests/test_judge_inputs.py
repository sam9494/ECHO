"""The judges see the passages exactly as the generator saw them, headers included (DEBT D-018),
whether the answer is judged live or again from a run's raw record (rejudge)."""

import json

import yaml

from echo.answer.generate import Answer, AnswerResult, AnswerSentence, passages
from echo.chunking.fixed import Chunk
from echo.evaluation import label as L
from echo.evaluation import run as R
from echo.evaluation.questions import GoldSpan, Question
from echo.search.fts import Hit


def _hit(i: int, *, start_s=None, page=None, status="confirmed") -> Hit:
    c = Chunk(id=f"c{i}", chunker="fixed-100-15", source_sha256="s", event_id="e", turn_index=0, ordinal=i,
              speaker_id="jensen-huang", speaker_status=status, section="main", text=f"text of chunk {i}",
              start_s=start_s, page_start=page)
    return Hit(chunk=c, rank=i + 1, score=1.0, event_title="CES 2025 Keynote", event_date="2025-01-07", event_url="u")


Q1 = Question(id="g99", text="What drives demand?", kind="general", gold=[GoldSpan(event_id="e", start_s=1.0, end_s=9.0)],
              reference_answer="Scaling laws.")
HITS = [_hit(0, start_s=1611.52, status="assumed"), _hit(1, page=4), _hit(2)]
RES = AnswerResult(question=Q1.text, hits=HITS, violations=[], shown=True, latency_ms=1, cost_usd=0.0,
                   answer=Answer(found=True, sentences=[AnswerSentence(text="At CES he said X.", citations=["p1"]),
                                                        AnswerSentence(text="Also Y.", citations=["p2", "p3"])]))


def test_judges_get_the_generators_passages_with_headers():
    inp = R.JudgeInput.from_result(Q1, RES)
    assert "\n\n".join(inp.passages.values()) == passages(HITS)
    p1 = inp.passages["p1"]
    assert 'event="CES 2025 Keynote"' in p1 and 'date="2025-01-07"' in p1 and 'where="at 26:51"' in p1
    assert "assumed from keynote captions" in p1
    assert R._test_case(inp, "faithfulness").retrieval_context == list(inp.passages.values())


def test_raw_record_rebuilds_the_same_judge_input():
    rec = {"found": True, "shown": True}
    raw = json.loads(json.dumps(R.raw_record(Q1, RES)))  # through JSON, as it is stored
    assert R.JudgeInput.from_raw(Q1, raw, rec) == R.JudgeInput.from_result(Q1, RES)


def test_citation_support_gets_only_the_cited_passages_with_headers():
    inp = R.JudgeInput.from_result(Q1, RES)
    sentences = R._test_case(inp, "citation_support").metadata["sentences"]
    assert sentences[0] == ("At CES he said X.", [inp.passages["p1"]])
    assert sentences[1][1] == [inp.passages["p2"], inp.passages["p3"]]
    assert sentences[1][1][0].startswith('<passage id="p2"') and 'where="page 4"' in sentences[1][1][0]


def test_rejudge_metrics_filter_leaves_out_retrieval_judges():
    inp = R.JudgeInput.from_result(Q1, RES)
    assert R.judge_jobs(inp, R.REJUDGE_METRICS) == ["faithfulness", "answer_relevancy", "citation_support"]
    assert "contextual_recall" in R.judge_jobs(inp)


def test_agreement_of_a_rejudged_run_uses_the_source_runs_labels(tmp_path, monkeypatch):
    rec = {"id": "g99", "judges": {"j": {"faithfulness": 1.0, "citation_support": 0.5}}}
    (tmp_path / "new.json").write_text(json.dumps({"run_id": "new", "answers_from": "old", "judges": ["j"], "questions": [rec]}))
    (tmp_path / "old.yaml").write_text(yaml.safe_dump({"g99": {"faithfulness": True, "citation_support": False}}))
    monkeypatch.setattr(L, "LABELS", tmp_path)
    monkeypatch.setattr(L, "load_result", lambda run_id: json.loads((tmp_path / f"{run_id}.json").read_text()))
    a = L.agreement("new")["j"]
    assert a["metrics"]["faithfulness"]["agree"] == 1 and a["metrics"]["citation_support"]["agree"] == 1
