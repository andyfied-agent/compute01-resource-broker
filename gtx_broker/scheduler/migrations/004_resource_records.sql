-- Durable resource events and model/service residency records.
-- Scheduler tasks remain the authoritative job queue.
CREATE TABLE IF NOT EXISTS resource_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    attempt_id INTEGER,
    lease_id TEXT,
    resource TEXT NOT NULL,
    event_type TEXT NOT NULL,
    from_state TEXT,
    to_state TEXT,
    details TEXT NOT NULL DEFAULT '{}',
    created_at TIMESTAMP NOT NULL,
    FOREIGN KEY (job_id) REFERENCES tasks(id),
    FOREIGN KEY (attempt_id) REFERENCES task_attempts(id)
);

CREATE INDEX IF NOT EXISTS idx_resource_events_job_id
    ON resource_events(job_id, id);
CREATE INDEX IF NOT EXISTS idx_resource_events_attempt_id
    ON resource_events(attempt_id, id);

CREATE TABLE IF NOT EXISTS resource_residency (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    attempt_id INTEGER,
    resource TEXT NOT NULL,
    state TEXT NOT NULL,
    model_profile TEXT,
    started_at TIMESTAMP NOT NULL,
    ended_at TIMESTAMP,
    details TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (job_id) REFERENCES tasks(id),
    FOREIGN KEY (attempt_id) REFERENCES task_attempts(id)
);

CREATE INDEX IF NOT EXISTS idx_resource_residency_job_id
    ON resource_residency(job_id, id);
CREATE INDEX IF NOT EXISTS idx_resource_residency_attempt_id
    ON resource_residency(attempt_id, id);
