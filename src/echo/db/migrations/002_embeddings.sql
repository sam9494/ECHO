-- v1: chunk vectors for vector and hybrid search (DECISIONS.md P1-15).
-- One row per (chunk, embedder), so several embedding models can live side by side, like chunkers do.
-- No index yet: an exact scan over a few thousand rows takes milliseconds (DEBT.md D-024).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chunk_embeddings (
    chunk_id    text NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,  -- rebuilding chunks drops their vectors
    embedder    text NOT NULL,                                          -- e.g. bge-m3
    embedding   vector NOT NULL,                                        -- unit length
    PRIMARY KEY (chunk_id, embedder)
);
