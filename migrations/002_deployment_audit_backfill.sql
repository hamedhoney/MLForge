-- MLForge migration 002
-- Historical deployment provenance and backfill support.
-- Does not modify existing inference telemetry.

BEGIN;

ALTER TABLE public.model_deployment_audit
    ADD COLUMN IF NOT EXISTS record_source
        VARCHAR(32) NOT NULL DEFAULT 'live';

ALTER TABLE public.model_deployment_audit
    ADD COLUMN IF NOT EXISTS source_url
        TEXT;

ALTER TABLE public.model_deployment_audit
    ADD COLUMN IF NOT EXISTS deployed_at
        TIMESTAMPTZ;

ALTER TABLE public.model_deployment_audit
    ADD COLUMN IF NOT EXISTS backfilled_at
        TIMESTAMPTZ;

ALTER TABLE public.model_deployment_audit
    ADD COLUMN IF NOT EXISTS evidence_verified_at
        TIMESTAMPTZ;

-- Constrain the origin of each record.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'ck_deployment_audit_record_source'
          AND conrelid =
              'public.model_deployment_audit'::regclass
    ) THEN
        ALTER TABLE public.model_deployment_audit
        ADD CONSTRAINT ck_deployment_audit_record_source
        CHECK (
            record_source IN (
                'live',
                'historical_backfill'
            )
        );
    END IF;
END
$$;

-- Backfilled records must have an insertion timestamp
-- and a source reference.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'ck_deployment_audit_backfill_metadata'
          AND conrelid =
              'public.model_deployment_audit'::regclass
    ) THEN
        ALTER TABLE public.model_deployment_audit
        ADD CONSTRAINT ck_deployment_audit_backfill_metadata
        CHECK (
            record_source <> 'historical_backfill'
            OR (
                backfilled_at IS NOT NULL
                AND source_url IS NOT NULL
                AND length(trim(source_url)) > 0
            )
        );
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS
    ix_deployment_audit_record_source
ON public.model_deployment_audit (
    record_source,
    created_at DESC
);

COMMIT;
