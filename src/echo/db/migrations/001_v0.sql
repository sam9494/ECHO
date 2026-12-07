-- v0: chunks with full-text search, events for display, and a log of every LLM call.

CREATE TABLE events (
    id          text PRIMARY KEY,
    title       text NOT NULL,
    date        date NOT NULL,
    kind        text NOT NULL,
    url         text NOT NULL          -- where a reader can check the source (video or PDF)
);

CREATE TABLE chunks (
    id              text PRIMARY KEY,
    chunker         text NOT NULL,     -- e.g. fixed-100-15; several chunkers can live side by side
    source_sha256   text NOT NULL,     -- the L0 raw file this text came from
    event_id        text NOT NULL REFERENCES events(id),
    turn_index      int  NOT NULL,
    ordinal         int  NOT NULL,
    speaker_id      text NOT NULL,
    speaker_status  text NOT NULL CHECK (speaker_status IN ('labeled', 'assumed')),
    section         text NOT NULL,
    text            text NOT NULL,
    start_s         real,
    end_s           real,
    page_start      int,
    page_end        int,
    tsv             tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX chunks_tsv ON chunks USING gin (tsv);
CREATE INDEX chunks_chunker ON chunks (chunker);

CREATE TABLE llm_calls (
    id              bigserial PRIMARY KEY,
    at              timestamptz NOT NULL DEFAULT now(),
    purpose         text NOT NULL,     -- answer, judge:faithfulness, ...
    model           text NOT NULL,     -- provider:model
    prompt_version  text NOT NULL,
    run_id          text,              -- eval run, if any
    input           jsonb NOT NULL,
    output          jsonb,
    input_tokens    int,
    output_tokens   int,
    latency_ms      int,
    cost_usd        numeric(12, 6),
    error           text
);
CREATE INDEX llm_calls_run ON llm_calls (run_id);
