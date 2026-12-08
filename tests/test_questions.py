"""Checking a question set against the corpus by code, and running another question set (DECISIONS P1-37)."""

import json

import pytest

from echo import corpus
from echo.evaluation import questions as Q
from echo.evaluation import run as R

from .test_db import chunk, conn  # noqa: F401  (conn is a fixture)
from .test_retrieve import EV

E = EV.id
SAY = "we will build the factories of intelligence for every country in the world"


def corpus_for_checks(conn):  # noqa: F811
    corpus.write(conn, [(EV, "u")], [
        chunk("t1", f"Opening words. {SAY} today.").model_copy(update={"start_s": 100.0, "end_s": 130.0}),
        chunk("t2", "Robots learn in simulation before they work in factories.").model_copy(
            update={"start_s": 130.0, "end_s": 160.0}),
        chunk("pdf", "Revenue grew because demand for accelerated computing is strong across clouds.").model_copy(
            update={"start_s": None, "end_s": None, "page_start": 7, "page_end": 7}),
    ])


def q(qid, kind="general", gold=(), absent=(), **kw):
    extra = {"reference_answer": "x"} if kind != "unanswerable" else {}
    if kind == "hedged":
        extra["must_keep"] = ["will"]
    return Q.Question(id=qid, text="?", kind=kind, gold=[Q.GoldSpan(event_id=E, **g) for g in gold],
                      absent=list(absent), **extra, **kw)


def test_a_correct_question_set_has_no_problems(conn):  # noqa: F811
    corpus_for_checks(conn)
    qs = [q("ok1", gold=[{"start_s": 105, "end_s": 125, "quote": SAY}]),
          q("ok2", gold=[{"page": 7, "quote": "demand for accelerated computing is strong across clouds"}]),
          q("ok3", kind="unanswerable", absent=["quantum annealing", "Dell"])]
    assert Q.check(conn, qs, chunker="fixed-100-15") == []


def test_check_finds_every_kind_of_mistake(conn):  # noqa: F811
    corpus_for_checks(conn)
    qs = [q("noquote", gold=[{"start_s": 105, "end_s": 125}]),
          q("elsewhere", gold=[{"start_s": 105, "end_s": 125, "quote": "Robots learn in simulation before they work"}]),
          q("notthere", gold=[{"start_s": 105, "end_s": 125, "quote": "we will never build anything at all for anyone"}]),
          q("wrongpage", gold=[{"page": 8, "quote": "demand for accelerated computing is strong across clouds"}]),
          q("present", kind="unanswerable", absent=["simulation", "Dell"]),
          q("noabsent", kind="unanswerable")]
    got = {p.question_id: p.what for p in Q.check(conn, qs, chunker="fixed-100-15")}
    assert set(got) == {"noquote", "elsewhere", "notthere", "wrongpage", "present", "noabsent"}
    assert "not in" in got["elsewhere"] and "not found" in got["notthere"] and "'simulation'" in got["present"]
    assert {p.question_id for p in Q.check(conn, qs, chunker="fixed-100-15", strict=False)} == {
        "elsewhere", "notthere", "wrongpage", "present"}


def test_gold_must_not_lie_where_old_gold_lies(conn):  # noqa: F811
    corpus_for_checks(conn)
    old = [q("g01", gold=[{"start_s": 120, "end_s": 140}]), q("g02", gold=[{"page": 7, "quote": "Revenue grew"}])]
    new = [q("h1", gold=[{"start_s": 100, "end_s": 125, "quote": SAY}]),
           q("h2", gold=[{"page": 7, "quote": "demand for accelerated computing is strong across clouds"}]),
           q("h3", gold=[{"start_s": 100, "end_s": 119, "quote": SAY}])]
    got = Q.check(conn, new, chunker="fixed-100-15", against=old)
    assert [(p.question_id, p.what.split()[-1]) for p in got] == [("h1", "g01"), ("h2", "g02")]


def test_absent_is_only_for_unanswerable_questions():
    with pytest.raises(ValueError, match="unanswerable"):
        q("x", gold=[{"start_s": 1, "end_s": 2, "quote": "a"}], absent=["b"])


def test_the_default_question_set_and_its_hash_are_unchanged():
    assert Q.file_label(Q.QUESTIONS_FILE) == "eval/questions.yaml" and len(Q.load()) == 50


def test_rejudge_reads_the_question_set_of_its_source_run(tmp_path, monkeypatch):
    # refused before any connection or model call: a test that gets further would spend money
    qfile = tmp_path / "set.yaml"
    qfile.write_text("- {id: z1, kind: unanswerable, text: '?'}\n", encoding="utf-8")
    monkeypatch.setattr(R, "ROOT", tmp_path)
    src = tmp_path / "src.json"
    src.write_text(json.dumps({"run_id": "x", "question_file": "set.yaml", "question_set_version": "stale"}))
    with pytest.raises(RuntimeError, match="set.yaml"):
        R.rejudge(str(src))
    monkeypatch.undo()
    src.write_text(json.dumps({"run_id": "x", "question_set_version": "stale"}))  # before P1-37: the default set
    with pytest.raises(RuntimeError, match="questions.yaml"):
        R.rejudge(str(src))
