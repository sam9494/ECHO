from echo.text import captions
from echo.text.pdf_turns import Line, LayoutError, parse_lines
import pytest

AUTO = {"events": [
    {"tStartMs": 0, "dDurationMs": 2000, "segs": [{"utf8": "[Music]"}]},
    {"tStartMs": 1000, "wWinId": 1, "aAppend": 1, "segs": [{"utf8": "\n"}]},
    {"tStartMs": 2000, "dDurationMs": 3000, "segs": [{"utf8": "hello"}, {"utf8": " everybody", "tOffsetMs": 500}]},
    {"tStartMs": 5000, "dDurationMs": 1000, "segs": [{"utf8": "welcome", "tOffsetMs": 0}]},
]}
UPLOADED = {"events": [
    {"tStartMs": 0, "dDurationMs": 4000, "segs": [{"utf8": "[Applause]"}]},
    {"tStartMs": 4000, "dDurationMs": 2000, "segs": [{"utf8": "Hello,\xa0\neverybody."}]},
    {"tStartMs": 6000, "dDurationMs": 1000, "segs": [{"utf8": "________________"}]},
    {"tStartMs": 7000, "dDurationMs": 1500, "segs": [{"utf8": ">> Welcome to <font color=#E7D500FF>GTC.</font>"}]},
]}


def test_auto_captions_keep_word_times_and_drop_noise():
    assert captions.is_auto(AUTO)
    toks = captions.tokens(AUTO)
    assert [t.text for t in toks] == ["hello", "everybody", "welcome"]
    assert [t.t_s for t in toks] == [2.0, 2.5, 5.0]
    assert toks[0].t_end_s == 2.5 and toks[-1].t_end_s == 6.0


def test_uploaded_captions_use_line_times():
    assert not captions.is_auto(UPLOADED)
    toks = captions.tokens(UPLOADED)
    assert [t.text for t in toks] == ["Hello,", "everybody.", "Welcome", "to", "GTC."]
    assert {(t.t_s, t.t_end_s) for t in toks[:2]} == {(4.0, 6.0)}


def test_pick_track_prefers_uploaded():
    assert captions.pick_track({"a": AUTO, "u": UPLOADED}) == "u"
    assert captions.pick_track({"a": AUTO}) == "a"
    assert captions.pick_track({}) is None


def test_keynote_is_one_turn_with_assumed_speaker():
    [t] = captions.turns(UPLOADED, source_sha256="s", event_id="e", speaker_id="jensen-huang")
    assert t.speaker_status == "assumed" and t.section == "keynote" and t.text.startswith("Hello,")


def L(page, y, text, font="Arial", size=10.1, x=54, spans=None):
    return Line(page, y, x, size, font, text, spans or [(font, text)])


DOTS = "." * 40


def factset_lines():
    return [
        L(2, 90, "CORPORATE PARTICIPANTS", "Arial,Bold", 18),
        L(2, 124, "Jensen Huang", "Franklin Gothic Medium", 12),
        L(2, 360, "MANAGEMENT DISCUSSION SECTION", "Arial,Bold", 18),
        L(2, 401, "Operator: Good afternoon.", "Georgia,Bold", spans=[("Georgia,Bold", "Operator:"), ("Arial", " Good afternoon.")]),
        L(2, 481, DOTS, "Times New Roman", 7.9),
        L(2, 494, "Jensen Huang", "Franklin Gothic Medium", 13.9),
        L(2, 511, "Co-Founder, President, Chief Executive Officer", "Franklin Gothic Medium", 9.1),
        L(2, 528, "Thanks, Colette. Revenue grew year-"),
        L(3, 75, "over-year, and the AI-"),
        L(3, 89, "native companies are scaling."),
        L(3, 130, DOTS, "Times New Roman", 7.9),
        L(3, 150, "QUESTION AND ANSWER SECTION", "Arial,Bold", 18),
        L(3, 231, "Vivek Arya", "Franklin Gothic Medium", 12),
        L(3, 246, "Analyst, BofA Securities, Inc.", "Franklin Gothic Medium", 7.9),
        L(3, 227, "Q", "Arial", 28.1, x=536),
        L(3, 262, "How big is inference?"),
        L(3, 328, DOTS, "Times New Roman", 7.9),
        L(3, 341, "Jen Hsun Huang", "Franklin Gothic Medium", 12),
        L(3, 337, "A", "Arial", 28.1, x=539),
        L(3, 372, "Well, we would like to serve all of it."),
    ]


def speaker_of(name):
    return {"jensen huang": "jensen-huang", "jen hsun huang": "jensen-huang"}.get(name.casefold(), name.casefold().replace(" ", "-"))


def test_factset_turns_speakers_sections_and_pages():
    turns = parse_lines(sorted(factset_lines(), key=lambda l: (l.page, l.y, l.x)), source_sha256="s", event_id="e", speaker_of=speaker_of)
    assert [(t.speaker_id, t.section) for t in turns] == [
        ("operator", "prepared"), ("jensen-huang", "prepared"), ("vivek-arya", "qa"), ("jensen-huang", "qa")]
    j = turns[1]
    assert j.text == "Thanks, Colette. Revenue grew year-over-year, and the AI-native companies are scaling."
    assert {t.page for t in j.tokens} == {2, 3}
    assert turns[3].text == "Well, we would like to serve all of it."
    assert [t.index for t in turns] == [0, 1, 2, 3]


def test_unknown_layout_is_refused():
    with pytest.raises(LayoutError):
        parse_lines([L(2, 100, "Presentation", "BloombergSans", 14)], source_sha256="s", event_id="e", speaker_of=speaker_of)
