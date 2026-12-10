"""Retrieval for v0: PostgreSQL full-text search.

A question's words are ORed (any word may match) and chunks are ranked by ts_rank with length
normalisation. ANDing all words (plainto/websearch_to_tsquery) returns nothing for most natural
questions, which would make the baseline measure the query syntax instead of the retrieval.
"""

from __future__ import annotations

from pydantic import BaseModel

from echo.chunking.fixed import Chunk


class Hit(BaseModel):
    chunk: Chunk
    rank: int  # 1-based
    score: float
    event_title: str
    event_date: str
    event_url: str
    # v7g (P1-38): the text and start shown to the generator, judges and users, widened with the neighbouring
    # chunks' words. None: not widened. chunk keeps the original, which Recall and MRR use.
    passage: str | None = None
    passage_start_s: float | None = None
    passage_speaker: str | None = None  # v5a (P1-40): the header's speaker, from diarization; None: from the chunk
    event_kind: str | None = None  # keynote, panel, ... (v5b, P1-48: a panel's passages say how he was found)

    @property
    def shown_text(self) -> str:
        return self.passage if self.passage is not None else self.chunk.text

    @property
    def shown_start_s(self) -> float | None:
        return self.passage_start_s if self.passage is not None else self.chunk.start_s


# the columns every search returns, in the order to_hits() reads them; {score} is the search's own score
COLUMNS = """c.id, c.chunker, c.source_sha256, c.event_id, c.turn_index, c.ordinal, c.speaker_id, c.speaker_status,
       c.section, c.text, c.start_s, c.end_s, c.page_start, c.page_end, c.context,
       {score} AS score, e.title, e.date::text, e.url, c.speakers, e.kind"""  # context: read by the reranker only (v7e, P1-33)

_SQL = """
WITH q AS (
    SELECT to_tsquery('simple', string_agg(quote_literal(lexeme), ' | ')) AS q
    FROM unnest(to_tsvector('english', %(question)s)) AS t
)
SELECT {columns}
FROM chunks c JOIN events e ON e.id = c.event_id, q
WHERE c.chunker = %(chunker)s AND q.q IS NOT NULL AND c.tsv @@ q.q
ORDER BY score DESC, c.id
LIMIT %(k)s
""".format(columns=COLUMNS.format(score="ts_rank(c.tsv, q.q, 1)"))

_FIELDS = ["id", "chunker", "source_sha256", "event_id", "turn_index", "ordinal", "speaker_id", "speaker_status",
           "section", "text", "start_s", "end_s", "page_start", "page_end", "context"]


def to_hits(rows) -> list[Hit]:
    return [
        Hit(chunk=Chunk(**dict(zip(_FIELDS, r[:15])), speakers=r[19]), rank=i + 1, score=r[15], event_title=r[16],
            event_date=r[17], event_url=r[18], event_kind=r[20])
        for i, r in enumerate(rows)
    ]


def search(conn, question: str, k: int = 10, chunker: str = "fixed-100-15") -> list[Hit]:
    return to_hits(conn.execute(_SQL, {"question": question, "k": k, "chunker": chunker}).fetchall())
