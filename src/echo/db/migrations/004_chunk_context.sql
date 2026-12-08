-- v4 (DECISIONS.md P1-22): text that is searched but never shown, e.g. the analyst question an answer replies to.
-- Full-text search covers text and context. With no context (every older corpus) tsv is exactly what it was.
ALTER TABLE chunks ADD COLUMN context text;
DROP INDEX chunks_tsv;
ALTER TABLE chunks DROP COLUMN tsv;
ALTER TABLE chunks ADD COLUMN tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', text || ' ' || coalesce(context, ''))) STORED;
CREATE INDEX chunks_tsv ON chunks USING gin (tsv);
