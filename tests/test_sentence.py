"""Sentence chunks and the analyst questions they carry (DECISIONS.md P1-22)."""

import pytest

from echo.chunking import sentence
from echo.search.embed import embed_text
from echo.text import qa
from echo.text.models import Token, Turn


def toks(text, page=None):
    return [Token(text=w, t_s=i * 0.5, t_end_s=i * 0.5 + 0.4, page=page) for i, w in enumerate(text.split())]


def turn(text, index=0, speaker="jensen-huang", section="keynote", page=None):
    return Turn(source_sha256="abc", event_id="e", index=index, speaker_id=speaker, speaker_status="assumed",
                section=section, tokens=toks(text, page))


@pytest.mark.parametrize("word, ends", [
    ("done.", True), ("why?", True), ("wow!", True), ('said."', True), ("(really.)", True), ("it.”", True),
    ("U.S.", False), ("Mr.", False), ("e.g.", False), ("Inc.", False), ("$0.5", False), ("3.5x", False), ("and", False),
])
def test_what_ends_a_sentence(word, ends):
    assert sentence.ends_sentence(word) is ends


def test_sentences_keep_a_trailing_fragment():
    t = toks("We grow. The U.S. market is big? Yes and then")
    assert sentence.sentences(t) == [(0, 2), (2, 7), (7, 10)]


def sents(*lengths):
    out, a = [], 0
    for n in lengths:
        out.append((a, a + n))
        a += n
    return out


def test_chunks_are_whole_sentences_and_overlap_by_the_last_one():
    s = sents(40, 30, 20, 25, 10, 35)
    ws = sentence.pack(s, size=100, max_overlap=30)
    ends = {b for _, b in s}
    starts = {a for a, _ in s}
    for a, b in ws:
        assert b - a <= 100 and a in starts and b in ends
    assert ws[0] == (0, 90)                       # 40 + 30 + 20; adding 25 would make 115
    assert ws[1][0] == 70                         # starts again with the 20-word sentence
    assert set().union(*(range(a, b) for a, b in ws)) == set(range(160))


def test_a_long_last_sentence_is_not_repeated():
    ws = sentence.pack(sents(50, 45, 30), size=100, max_overlap=30)
    assert ws == [(0, 95), (95, 125)]             # the 45-word sentence is over 30 words: no overlap


def test_a_sentence_longer_than_size_is_cut_on_its_own():
    ws = sentence.pack(sents(10, 230, 10), size=100, max_overlap=30)
    assert ws == [(0, 10), (10, 110), (110, 210), (210, 240), (240, 250)]


def test_bad_overlap():
    with pytest.raises(ValueError):
        sentence.pack(sents(5), size=10, max_overlap=10)


def test_sentence_chunks_carry_anchors_ids_and_context():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(40))  # 280 words
    cs = sentence.chunk_turn(turn(text), size=100, label="+whisperx", context="What about China?")
    assert cs[0].chunker == "sent-100+whisperx" and all(c.text.endswith("words.") for c in cs)
    assert all(len(c.text.split()) <= 100 for c in cs) and cs[1].text.split()[:2] == ["Sentence", "number"]
    assert cs[1].start_s == 91 * 0.5 and cs[0].context == "What about China?"
    assert [c.id for c in cs] == [c.id for c in sentence.chunk_turn(turn(text), label="+whisperx")]
    pdf = sentence.chunk_turn(turn("One. Two.", section="qa", page=7))
    assert (pdf[0].page_start, pdf[0].page_end) == (7, 7)


def test_embedding_text_puts_the_chunk_first():
    assert embed_text("Answer.", None) == "Answer."
    assert embed_text("Answer.", "Q?") == "Answer.\n\nQuestion: Q?"


# ---------- which question an answer replies to ----------

def call(*turns_):
    return [turn(text, index=i, speaker=who, section=section) for i, (who, section, text) in enumerate(turns_)]


def test_answers_get_the_question_the_operator_announced():
    ts = call(
        ("jensen-huang", "prepared", "Welcome everyone."),
        ("operator", "qa", "Your first question comes from the line of Joe Moore with Morgan Stanley."),
        ("joe-moore", "qa", "What about China?"),
        ("colette-kress", "qa", "Let me start."),
        ("jensen-huang", "qa", "We are considering it."),
        ("operator", "qa", "Your next question comes from Ben Reitzes with Melius."),
        ("ben-reitzes", "qa", "How big is the build-out?"),
        ("jensen-huang", "qa", "Three to four trillion."),
        ("operator", "qa", "There are no further questions at this time. I turn the call back to Jensen."),
        ("jensen-huang", "qa", "Thank you all."),
    )
    got = qa.questions(ts)
    assert got[("abc", 4)] == "What about China?" and got[("abc", 3)] == "What about China?"
    assert got[("abc", 7)] == "How big is the build-out?"
    assert ("abc", 0) not in got and ("abc", 9) not in got   # opening and closing remarks answer nothing
    assert ("abc", 2) not in got                              # the question itself
