BEGIN;

CREATE TABLE IF NOT EXISTS public.monitoring_incidents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    github_issue_number BIGINT NOT NULL UNIQUE,
    github_issue_url TEXT NOT NULL,
    model_version VARCHAR(64) NOT NULL,
    rule_id VARCHAR(128) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'open',
    acknowledged_by VARCHAR(128),
    acknowledged_at TIMESTAMPTZ,
    resolved_by VARCHAR(128),
    resolved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_monitoring_incident_status
        CHECK (status IN ('open', 'acknowledged', 'resolved'))
);

CREATE TABLE IF NOT EXISTS public.monitoring_incident_events (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    incident_id BIGINT NOT NULL
        REFERENCES public.monitoring_incidents(id),
    github_delivery_id VARCHAR(128) NOT NULL UNIQUE,
    event_type VARCHAR(64) NOT NULL,
    previous_status VARCHAR(32),
    new_status VARCHAR(32) NOT NULL,
    actor VARCHAR(128) NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_monitoring_incidents_status
ON public.monitoring_incidents (status, updated_at DESC);

CREATE INDEX IF NOT EXISTS ix_monitoring_incident_events_incident
ON public.monitoring_incident_events (incident_id, recorded_at DESC);

COMMIT;
