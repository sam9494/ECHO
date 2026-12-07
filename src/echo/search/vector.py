"""Vector search over chunk_embeddings: cosine distance, exact scan (no index yet, DEBT.md D-024)."""

from __future__ import annotations

from echo.search.embed import literal
from echo.search.fts import COLUMNS, Hit, to_hits

_SQL = """
SELECT {columns}
FROM chunk_embeddings v JOIN chunks c ON c.id = v.chunk_id JOIN events e ON e.id = c.event_id
WHERE v.embedder = %(embedder)s AND c.chunker = %(chunker)s
ORDER BY v.embedding <=> %(q)s::vector, c.id
LIMIT %(k)s
""".format(columns=COLUMNS.format(score="1 - (v.embedding <=> %(q)s::vector)"))


def search(conn, query_vec: list[float], *, embedder: str, k: int = 10, chunker: str = "fixed-100-15") -> list[Hit]:
    """Chunks closest to the query vector; score is the cosine similarity."""
    return to_hits(conn.execute(_SQL, {"q": literal(query_vec), "embedder": embedder, "k": k, "chunker": chunker}).fetchall())
