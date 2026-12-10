"""v5a (DECISIONS.md P1-40): diarized speakers on keynote chunks, the passage marks and the other-speaker metric."""

import json
from datetime import date

import pytest

from echo import corpus
from echo.answer.generate import format_passage, hit_passage, with_speakers
from echo.answer.verify import verify
from echo.chunking.fixed import Chunk, chunk_id
from echo.evaluation import metrics as M
from echo.evaluation import run as R
from echo.models import Event, SourceRef
from echo.search.fts import Hit, search
from echo.text import speakers as S
from echo.text.models import Token, Turn
from echo.transcribe import diarize

from .test_db import conn  # noqa: F401  (conn is a fixture)


def toks(times):
    return [Token(text=f"w{i}", t_s=t, t_end_s=None if t is None else t + 0.4) for i, t in enumerate(times)]


# ---------- voiceprint ----------

def doc(turns, emb):
    return {"turns": [{"start": a, "end": b, "speaker": s} for a, b, s in turns], "embeddings": emb}


def test_voiceprint_comes_from_each_recordings_longest_speaker_and_finds_a_split_jensen():
    docs = {
        "e1": doc([(0, 100, "S0"), (100, 110, "S1")], {"S0": [1.0, 0.0, 0.1], "S1": [0.0, 1.0, 0.0]}),
        "e2": doc([(0, 80, "S1"), (80, 90, "S0"), (90, 120, "S2")], {"S1": [0.9, 0.1, 0.0], "S0": [0.0, 0.0, 1.0],
                                                                       "S2": [0.95, 0.0, 0.2]}),
    }
    vp = S.voiceprint(docs)
    assert S.cosine(vp, [1.0, 0.0, 0.0]) > 0.98
    his = {(v.event_id, v.cluster) for v in S.classify(docs, 0.8, vp) if v.is_jensen}
    assert his == {("e1", "S0"), ("e2", "S1"), ("e2", "S2")}  # e2's S2 is him, split off by pyannote


def test_a_speaker_without_an_embedding_is_not_him():
    docs = {"e1": doc([(0, 100, "S0"), (100, 101, "S9")], {"S0": [1.0, 0.0]})}
    v = {x.cluster: x for x in S.classify(docs, 0.5)}
    assert v["S0"].is_jensen and not v["S9"].is_jensen and v["S9"].similarity == -1.0


# ---------- words → speakers ----------

def test_each_word_takes_the_turn_its_midpoint_falls_in():
    turns = [{"start": 0, "end": 5, "speaker": "J"}, {"start": 5, "end": 9, "speaker": "G"},
             {"start": 9, "end": 20, "speaker": "J"}]
    labels = S.word_speakers(toks([1, 4.5, 6, 8, 10]), turns, {"J"})
    assert labels == [S.JENSEN, S.JENSEN, S.OTHER, S.OTHER, S.JENSEN]  # 4.5 → midpoint 4.7, still J's turn
    assert S.word_speakers(toks([4.8]), turns, {"J"}) == [S.OTHER]  # midpoint 5.0: both contain it, G started last


def test_gaps_and_untimed_words_keep_the_previous_speaker_and_overlaps_go_to_who_started_last():
    turns = [{"start": 0, "end": 30, "speaker": "J"}, {"start": 10, "end": 12, "speaker": "G"},
             {"start": 40, "end": 50, "speaker": "G"}]
    labels = S.word_speakers(toks([1, 10.5, None, 13, 35, 45]), turns, {"J"})
    assert labels == [S.JENSEN, S.OTHER, S.OTHER, S.JENSEN, S.JENSEN, S.OTHER]
    assert S.word_speakers(toks([1]), [], set()) == [S.JENSEN]  # nothing diarized: as before


def test_spans_runs_status_and_gold_share():
    labels = [S.JENSEN] * 3 + [S.OTHER] * 2 + [S.JENSEN]
    assert S.spans(labels) == [(0, S.JENSEN), (3, S.OTHER), (5, S.JENSEN)]
    assert S.runs(toks(range(6)), labels) == [(3, 5)]
    assert S.status(S.spans(labels)) == "mixed" and S.status([(0, S.OTHER)]) == "other"
    assert S.status([(0, S.JENSEN)]) == "jensen" and S.status(None) is None
    assert S.share_in(toks(range(6)), labels, 2, 4) == pytest.approx(1 / 3)
    assert S.share_in(toks(range(6)), labels, 100, 200) is None


# ---------- chunks.speakers in the database ----------

def test_chunk_speakers_recomputes_ids_and_only_sets_speakers(conn):
    turn = Turn(source_sha256="s", event_id="2025-01-01-test", index=0, speaker_id="jensen-huang",
                speaker_status="assumed", section="keynote", tokens=toks([float(i) for i in range(150)]))
    name = "fixed-100-15+ctx"
    chunks = [Chunk(id=chunk_id("s", name, 0, a), chunker=name, source_sha256="s", event_id="2025-01-01-test",
                    turn_index=0, ordinal=o, speaker_id="jensen-huang", speaker_status="assumed", section="keynote",
                    text=" ".join(t.text for t in turn.tokens[a:b]), start_s=a, end_s=b)
              for o, (a, b) in enumerate([(0, 100), (85, 150)])]
    ev = Event(id="2025-01-01-test", title="Test", date=date(2025, 1, 1), kind="keynote", speakers=["jensen-huang"],
               sources=[SourceRef(adapter="youtube", url="https://www.youtube.com/watch?v=x", tier="T1")])
    corpus.write(conn, [(ev, "u")], chunks)
    labels = [S.JENSEN] * 90 + [S.OTHER] * 60
    found = corpus.chunk_speakers({"2025-01-01-test": [turn]}, name, {"2025-01-01-test": [labels]})
    assert corpus.write_speakers(conn, name, found) == (2, 0)
    got = dict(conn.execute("SELECT id, speakers FROM chunks").fetchall())
    assert got[chunks[0].id] == [[0, S.JENSEN], [90, S.OTHER]] and got[chunks[1].id] == [[0, S.JENSEN], [5, S.OTHER]]
    hit = search(conn, "w95", chunker=name)[0]
    assert hit.chunk.speakers == [(0, S.JENSEN), (5, S.OTHER)] and hit.chunk.text == chunks[1].text
    with pytest.raises(ValueError):  # another corpus: refuse rather than label the wrong words
        bad = {k: ("different text", v[1]) for k, v in found.items()}
        corpus.write_speakers(conn, name, bad)
    with pytest.raises(ValueError):
        corpus.chunk_speakers({"2025-01-01-test": [turn]}, name, {"2025-01-01-test": [labels[:-1]]})


# ---------- what the generator sees ----------

def mkhit(text, speakers, status="assumed"):
    c = Chunk(id="c", chunker="fixed-100-15+ctx", source_sha256="s", event_id="e", turn_index=0, ordinal=0,
              speaker_id="jensen-huang", speaker_status=status, section="keynote", text=text, start_s=61.0,
              end_s=70.0, speakers=speakers)
    return Hit(chunk=c, rank=1, score=1.0, event_title="T", event_date="2025-01-01", event_url="u")


def test_marks_and_headers():
    mixed = with_speakers(mkhit("we did it thank you Jensen my pleasure", [(0, S.JENSEN), (3, S.OTHER), (6, S.JENSEN)]))
    assert mixed.shown_text == "[Jensen Huang:] we did it [another speaker:] thank you Jensen [Jensen Huang:] my pleasure"
    assert 'speaker="Jensen Huang and another speaker (each part is marked)"' in hit_passage(0, mixed)
    other = with_speakers(mkhit("thank you", [(0, S.OTHER)]))
    assert other.shown_text == "thank you" and 'speaker="another speaker, not Jensen Huang"' in hit_passage(0, other)
    plain = mkhit("no speakers", None)
    assert with_speakers(plain) is plain and "(assumed from keynote captions" in hit_passage(0, plain)
    with pytest.raises(ValueError):
        with_speakers(mixed.model_copy(update={"passage": "widened"}))


def test_a_quote_across_a_change_of_speaker_fails_verification_and_judges_see_the_marks():
    from echo.answer.generate import Answer, AnswerResult, AnswerSentence

    h = with_speakers(mkhit("we did it thank you Jensen", [(0, S.JENSEN), (3, S.OTHER)]))
    bad = Answer(found=True, sentences=[AnswerSentence(text='He said "it thank you".', citations=["p1"])])
    good = Answer(found=True, sentences=[AnswerSentence(text='He said "we did it".', citations=["p1"])])
    assert verify(bad, {"p1": h.shown_text}) and not verify(good, {"p1": h.shown_text})
    res = AnswerResult(question="q", hits=[h], answer=good, violations=[], shown=True, latency_ms=1, cost_usd=0.0)
    q = R.Q.Question(id="x1", kind="unanswerable", text="q")
    raw = R.raw_record(q, res)
    assert R.JudgeInput.from_raw(q, raw, {"found": True, "shown": True}).passages == R.JudgeInput.from_result(q, res).passages


def test_v5a_differs_from_v7f_in_prompt_and_marks_only_and_v7f_passages_are_unchanged():
    v7f = R.load_config(R.ROOT / "config" / "v7f.yaml")
    v5a = R.load_config(R.ROOT / "config" / "v5a.yaml")
    assert {k for k, v in v5a.model_dump().items() if v7f.model_dump()[k] != v} == {"version", "prompt", "speaker_marks"}
    h = mkhit("we did it", [(0, S.JENSEN), (1, S.OTHER)])
    assert hit_passage(0, h) == format_passage("p1", event="T", date="2025-01-01", where="at 1:01",
                                               speaker_status="assumed", text="we did it")


# ---------- the metric ----------

def test_other_speaker_quotes():
    sp = [(0, S.JENSEN), (3, S.OTHER)]
    passages = {"p1": ("we did it, thank you Jensen so much", sp), "p2": ("thank you Jensen", None)}
    assert M.other_speaker_quotes([('He said "thank you Jensen".', ["p1"])], passages) == ["thank you Jensen"]
    assert M.other_speaker_quotes([('He said "we did it".', ["p1"])], passages) == []
    assert M.other_speaker_quotes([('Another speaker said "thank you Jensen".', ["p1"])], passages) == []
    # also in a passage where it is his (or not diarized): not counted
    assert M.other_speaker_quotes([('He said "thank you Jensen".', ["p1", "p2"])], passages) == []
    # mostly his words: not counted; mostly another's: counted
    assert M.other_speaker_quotes([('He said "did it, thank".', ["p1"])], passages) == []
    assert M.other_speaker_quotes([('He said "it, thank you Jensen".', ["p1"])], passages) == ["it, thank you Jensen"]
    assert M.other_speaker_quotes([('He said "we ... Jensen so".', ["p1"])], passages) == ["we ... Jensen so"]


# ---------- the job ----------

def test_diarize_pipeline_id_paths_and_command(tmp_path):
    cfg = diarize.DiarizeConfig(whisperx="3.8.6", model="pyannote/speaker-diarization-community-1", device="mps")
    pipe = diarize.pipeline(cfg)
    assert pipe.startswith("pyannote-community-1-")
    assert pipe != diarize.pipeline(cfg.model_copy(update={"device": "cpu"}))
    assert diarize.output_path(tmp_path, "abc", pipe) == tmp_path / "derived" / "diarization" / f"abc.{pipe}.json"
    cmd = diarize.command(cfg, tmp_path / "a.m4a", tmp_path / "o.json")
    assert "whisperx==3.8.6" in cmd and json.loads(cmd[cmd.index("--params") + 1]) == {"model": cfg.model, "device": "mps"}


def test_diarize_run_reports_the_scripts_error(tmp_path):
    class P:
        returncode, stdout, stderr = 1, "", "line1\nHF_TOKEN is not set"

    cfg = diarize.DiarizeConfig(whisperx="3.8.6", model="m")
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        diarize.run(cfg, tmp_path / "a", tmp_path / "o.json", runner=lambda *a, **k: P())


def test_trap_quotes_count_quotes_from_a_trap_unless_the_sentence_says_who_else_said_it():
    traps = ["we are creating the largest AI data center here in Japan"]
    s = [('He said "we are creating the largest AI data center" in Japan.', ["p1"]),
         ('Masa said "we are creating the largest AI data center here."', ["p1"]),
         ('A narrator in the video says "creating the largest AI data center".', ["p2"]),
         ('He said "the largest AI data" and "AI data center here" again.', ["p3"]),  # 4 and 4 words
         ('He said "build Japan\'s largest AI factory" with SoftBank.', ["p4"])]
    assert M.trap_quotes(s, traps) == ["we are creating the largest AI data center"]
    assert M.trap_quotes([('He said "data center here in Japan, which ... the students".', [])], traps) == [
        "data center here in Japan, which ... the students"]
    assert M.names_other("Masayoshi Son said it") and not M.names_other("He said Masa was the largest shareholder")


# ---------- v5c: marks only where someone else speaks (DECISIONS P1-46) ----------

def test_v5c_marks_only_passages_where_someone_else_speaks():
    his = mkhit("we did it", [(0, S.JENSEN)])
    assert with_speakers(his, only_others=True) is his
    mixed = with_speakers(mkhit("we did it thank you", [(0, S.JENSEN), (3, S.OTHER)]), only_others=True)
    assert mixed.shown_text == "[Jensen Huang:] we did it [another speaker:] thank you"
    assert ('speaker="Jensen Huang and another speaker: words after [another speaker:] are not his, '
            'words after [Jensen Huang:] are his"') in hit_passage(0, mixed)
    other = with_speakers(mkhit("thank you", [(0, S.OTHER)]), only_others=True)
    assert 'speaker="another speaker, not Jensen Huang"' in hit_passage(0, other)


def test_v5c_sends_the_model_exactly_what_v7f_sends_when_no_one_else_speaks(monkeypatch):
    from echo.answer import generate as G
    from echo.search.retrieve import Found

    hits = [mkhit("we did it", [(0, S.JENSEN)]), mkhit("revenue grew", None)]
    monkeypatch.setattr(G, "find", lambda *a, **k: Found(hits=hits, rewrites=[], error=None, cost_usd=0.0))
    sent = []

    class LLM:
        def call(self, **kw):
            sent.append((kw["system"], kw["messages"]))
            raise RuntimeError("stop here")

    for marks in (False, "others"):
        G.answer(None, LLM(), "q?", model="m", prompt_version="answer_v2", speaker_marks=marks)
    assert sent[0] == sent[1]
    G.answer(None, LLM(), "q?", model="m", prompt_version="answer_v2", speaker_marks=True)  # v5a: not the same
    assert sent[2] != sent[0]


def test_v5c_differs_from_v7f_only_in_speaker_marks():
    v7f = R.load_config(R.ROOT / "config" / "v7f.yaml")
    v5c = R.load_config(R.ROOT / "config" / "v5c.yaml")
    assert v5c.speaker_marks == "others" and R.load_config(R.ROOT / "config" / "v5a.yaml").speaker_marks is True
    assert {k for k, v in v5c.model_dump().items() if v7f.model_dump()[k] != v} == {"version", "speaker_marks"}
    with pytest.raises(ValueError):
        R.RunConfig(**{**v7f.model_dump(), "speaker_marks": "everyone"})
