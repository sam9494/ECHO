import pytest

from echo.chunking.fixed import chunk_turn, windows
from echo.text.models import Token, Turn


@pytest.mark.parametrize("n", [0, 1, 99, 100, 101, 185, 186, 1000])
def test_windows_cover_every_word_with_exact_overlap(n):
    ws = windows(n, 100, 15)
    covered = set()
    for a, b in ws:
        assert 0 < b - a <= 100
        covered |= set(range(a, b))
    assert covered == set(range(n))
    for (a1, b1), (a2, _) in zip(ws, ws[1:]):
        assert b1 - a2 == 15
    assert len(ws) == (0 if n == 0 else 1 + max(0, -(-(n - 100) // 85)))


def test_bad_overlap():
    with pytest.raises(ValueError):
        windows(10, 10, 10)


def turn(n, index=0, timed=True):
    toks = [Token(text=f"w{i}", t_s=i * 0.5, t_end_s=i * 0.5 + 0.5) if timed else Token(text=f"w{i}", page=1 + i // 50) for i in range(n)]
    return Turn(source_sha256="abc", event_id="e", index=index, speaker_id="jensen-huang", speaker_status="assumed",
                section="keynote", tokens=toks)


def test_chunks_carry_anchors_and_stable_ids():
    cs = chunk_turn(turn(250))
    assert [len(c.text.split()) for c in cs] == [100, 100, 80]
    assert cs[1].text.split()[0] == "w85" and cs[1].start_s == 42.5 and cs[1].end_s == 92.5
    assert [c.id for c in cs] == [c.id for c in chunk_turn(turn(250))]
    assert len({c.id for c in cs}) == 3
    assert chunk_turn(turn(250, index=1))[0].id != cs[0].id
    pdf = chunk_turn(turn(120, timed=False))
    assert (pdf[0].page_start, pdf[0].page_end, pdf[0].start_s) == (1, 2, None)
