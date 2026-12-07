from echo.answer.generate import Answer, AnswerSentence
from echo.answer.verify import quote_in, verify

P = {"p1": "and so the more you buy the more you save okay", "p2": "We'll probably be 15 years early, if you picked 20."}


def ans(*sents, found=True):
    return Answer(found=found, sentences=[AnswerSentence(text=t, citations=c) for t, c in sents])


def kinds(a):
    return [v.kind for v in verify(a, P)]


def test_clean_answer_passes():
    assert kinds(ans(('He joked that "the more you buy, the more you save."', ["p1"]),
                     ("He thinks it will “probably be 15 years” ... early.", ["p2"]))) == []


def test_unknown_citation_and_missing_citation():
    assert kinds(ans(("Claim.", ["p9"]))) == ["unknown_citation"]
    assert kinds(ans(("Claim without source.", []))) == ["no_citation"]


def test_changed_word_in_quote_is_blocked():
    assert kinds(ans(('He said "the more you spend the more you save".', ["p1"]))) == ["quote_not_found"]


def test_quote_must_be_in_a_cited_passage_not_just_any():
    assert kinds(ans(('He said "the more you buy".', ["p2"]))) == ["quote_not_found"]


def test_ellipsis_pieces_must_keep_order():
    assert quote_in("the more you buy ... you save", P["p1"])
    assert not quote_in("you save ... the more you buy", P["p1"])


def test_not_found_answers_need_no_citation_but_empty_found_is_an_error():
    assert kinds(ans(("The passages do not cover this.", []), found=False)) == []
    assert kinds(Answer(found=True, sentences=[])) == ["empty_answer"]


def test_spacing_around_symbols_is_not_a_changed_word():
    assert quote_in("100% of software engineers", "100 % of software engineers in the future")
    assert quote_in("a $5 billion charge", "a $ 5 billion charge")
    assert not quote_in("90% of software engineers", "100 % of software engineers")
