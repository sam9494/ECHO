-- v3: a small work queue in PostgreSQL (DECISIONS.md P1-20). Workers take jobs with FOR UPDATE SKIP LOCKED,
-- so two workers never get the same job. key = what the job works on (source sha256 + pipeline version),
-- so the same work is never queued twice.

CREATE TABLE jobs (
    id          bigserial PRIMARY KEY,
    kind        text NOT NULL,                 -- e.g. transcribe
    key         text NOT NULL,
    payload     jsonb NOT NULL,
    status      text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'done', 'failed')),
    attempts    int  NOT NULL DEFAULT 0,       -- how many times a worker has started it
    error       text,                          -- the last error
    worker      text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    started_at  timestamptz,
    finished_at timestamptz,
    UNIQUE (kind, key)
);
CREATE INDEX jobs_queued ON jobs (kind, id) WHERE status = 'queued';
