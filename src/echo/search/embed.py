"""Chunk vectors for vector and hybrid search (DECISIONS.md P1-15).

BGE-M3 runs locally with sentence-transformers, which lives in the optional `embed` extra
(`uv sync --extra embed`): CI and everyday development do not install torch. Tests use a fake embedder.
The text embedded is the chunk text, followed by its search-only context when it has one (v4, P1-22).
"""

from __future__ import annotations

import hashlib
import threading
from typing import Protocol


class Embedder(Protocol):
    name: str  # stored with every vector, e.g. "bge-m3"

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Unit-length vectors, one per text."""
        ...


class BgeM3:
    name = "bge-m3"
    model_id = "BAAI/bge-m3"

    def __init__(self, batch_size: int = 32, max_seq_length: int = 512) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - depends on the optional extra
            raise RuntimeError("BGE-M3 needs the embed extra: uv sync --extra embed") from e
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SentenceTransformer(self.model_id, device=device)
        self.model.max_seq_length = max_seq_length  # chunks are ~130 tokens; the model allows 8192
        self.batch_size = batch_size
        self._lock = threading.Lock()  # eval questions run in threads; one model, one caller at a time

    def embed(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            vecs = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                     show_progress_bar=False)
        return [v.tolist() for v in vecs]


EMBEDDERS = {"bge-m3": BgeM3}


def get(name: str) -> Embedder:
    if name not in EMBEDDERS:
        raise KeyError(f"unknown embedder {name!r}; known: {', '.join(EMBEDDERS)}")
    return EMBEDDERS[name]()


def literal(vec: list[float]) -> str:
    """pgvector's text form, so no pgvector Python package is needed."""
    return "[" + ",".join(f"{x:.7g}" for x in vec) + "]"


def embed_text(text: str, context: str | None) -> str:
    """Chunk text first: if the model's 512-token limit cuts anything, it cuts the end of the context."""
    return text if not context else f"{text}\n\nQuestion: {context}"


def embed_missing(conn, embedder: Embedder, chunker: str, batch: int = 64, progress=None) -> int:
    """Embed this chunker's chunks that have no vector from this embedder yet. Returns how many were embedded."""
    rows = conn.execute(
        "SELECT c.id, c.text, c.context FROM chunks c LEFT JOIN chunk_embeddings v ON v.chunk_id = c.id AND v.embedder = %s "
        "WHERE c.chunker = %s AND v.chunk_id IS NULL ORDER BY c.id",
        (embedder.name, chunker),
    ).fetchall()
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        vecs = embedder.embed([embed_text(t, ctx) for _, t, ctx in part])
        with conn.transaction():
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO chunk_embeddings (chunk_id, embedder, embedding) VALUES (%s, %s, %s::vector)",
                                [(cid, embedder.name, literal(v)) for (cid, _, _), v in zip(part, vecs)])
        if progress:
            progress(min(i + batch, len(rows)), len(rows))
    return len(rows)


def coverage(conn, embedder: str, chunker: str) -> tuple[int, int]:
    """(chunks with a vector from this embedder, chunks of this chunker)."""
    return conn.execute(
        "SELECT count(v.chunk_id), count(*) FROM chunks c "
        "LEFT JOIN chunk_embeddings v ON v.chunk_id = c.id AND v.embedder = %s WHERE c.chunker = %s",
        (embedder, chunker),
    ).fetchone()


def version_in_db(conn, embedder: str, chunker: str) -> str:
    """Which chunks have vectors, and the context they were embedded with: changes when chunks are rebuilt or
    embedded again. Chunks without context hash as before v4, so older versions stay the same."""
    rows = conn.execute(
        "SELECT v.chunk_id, md5(c.context) FROM chunk_embeddings v JOIN chunks c ON c.id = v.chunk_id "
        "WHERE v.embedder = %s AND c.chunker = %s ORDER BY v.chunk_id",
        (embedder, chunker),
    ).fetchall()
    lines = (cid if ctx is None else f"{cid}\t{ctx}" for cid, ctx in rows)
    return hashlib.sha256((embedder + "\n" + "\n".join(lines)).encode()).hexdigest()[:12]


def copy_vectors(conn, embedder: str, from_chunker: str, to_chunker: str) -> int:
    """v5b (P1-48): give chunks of to_chunker the vectors of from_chunker's chunks at the same place of the same
    source with the same text and context (what the vector is computed from), so adding events re-embeds only
    the new chunks. Returns how many were copied."""
    cur = conn.execute(
        "INSERT INTO chunk_embeddings (chunk_id, embedder, embedding) "
        "SELECT n.id, v.embedder, v.embedding FROM chunks n "
        "JOIN chunks o ON o.chunker = %(from)s AND o.source_sha256 = n.source_sha256 AND o.turn_index = n.turn_index "
        "  AND o.ordinal = n.ordinal AND o.text = n.text AND o.context IS NOT DISTINCT FROM n.context "
        "JOIN chunk_embeddings v ON v.chunk_id = o.id AND v.embedder = %(emb)s "
        "WHERE n.chunker = %(to)s ON CONFLICT DO NOTHING",
        {"from": from_chunker, "to": to_chunker, "emb": embedder})
    conn.commit()
    return cur.rowcount
