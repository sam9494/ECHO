import pytest

from echo.chunking.fixed import Chunk
from echo.evaluation import metrics as M
from echo.evaluation.questions import GoldSpan


def chunk(event="e", start=None, end=None, text="x", cid="c"):
    return Chunk(id=cid, chunker="t", source_sha256="s", event_id=event, turn_index=0, ordinal=0, speaker_id="j",
                 speaker_status="labeled", section="qa", text=text, start_s=start, end_s=end)


def test_time_overlap_needs_five_seconds_or_the_whole_short_span():
    g = GoldSpan(event_id="e", start_s=100, end_s=130)
    assert M.hits(g, chunk(start=125, end=160))
    assert not M.hits(g, chunk(start=127, end=160))
    assert not M.hits(g, chunk(event="other", start=100, end=130))
    short = GoldSpan(event_id="e", start_s=100, end_s=103)
    assert M.hits(short, chunk(start=90, end=103))


def test_quote_match_needs_eight_words_in_a_row():
    g = GoldSpan(event_id="e", page=3, quote="we would like to serve all of it and I think we're on track")
    assert M.hits(g, chunk(text="Well, we would like to serve all of it."))  # 8 words
    assert not M.hits(g, chunk(text="like to serve all of it."))
    assert M.hits(GoldSpan(event_id="e", quote="AI bubble"), chunk(text="talk about an AI bubble"))


def test_retrieval_recall_and_reciprocal_rank():
    gold = [GoldSpan(event_id="e", start_s=0, end_s=10), GoldSpan(event_id="f", start_s=0, end_s=10)]
    ranked = [chunk(event="x", start=0, end=10, cid="1"), chunk(event="e", start=0, end=10, cid="2")]
    assert M.retrieval(gold, ranked) == {"recall": 0.5, "rr": 0.5}
    assert M.retrieval(gold, ranked, k=1) == {"recall": 0.0, "rr": 0.0}


def test_bootstrap_is_deterministic_and_brackets_the_mean():
    xs = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
    lo, hi = M.bootstrap_ci(xs)
    assert lo <= 0.7 <= hi and (lo, hi) == M.bootstrap_ci(xs)
    assert M.bootstrap_ci([]) is None


def test_paired_bootstrap_uses_shared_questions():
    a = {f"q{i}": 0.0 for i in range(30)}
    b = {**{f"q{i}": 1.0 for i in range(30)}, "extra": 0.0}
    d = M.paired_bootstrap(a, b)
    assert d["n"] == 30 and d["diff"] == 1.0 and d["significant"]
    same = M.paired_bootstrap(a, a)
    assert not same["significant"]


def test_cohen_kappa():
    assert M.cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert M.cohen_kappa([True, True, False, False], [True, False, True, False]) == pytest.approx(0.0)
    assert M.cohen_kappa([], []) is None
