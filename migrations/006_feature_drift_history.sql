BEGIN;

CREATE TABLE IF NOT EXISTS public.feature_drift_evaluations (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    github_run_id BIGINT NOT NULL UNIQUE,
    model_version VARCHAR(64) NOT NULL,
    reference_id VARCHAR(128) NOT NULL,
    dataset_sha256 CHAR(64) NOT NULL,
    window_start DATE NOT NULL,
    window_end_exclusive DATE NOT NULL,
    evaluated_at TIMESTAMPTZ NOT NULL,
    reference_sample_count INTEGER NOT NULL,
    production_sample_count INTEGER NOT NULL,
    overall_status VARCHAR(32) NOT NULL,
    critical_count INTEGER NOT NULL,
    warning_count INTEGER NOT NULL,
    insufficient_data_count INTEGER NOT NULL,
    report_sha256 CHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT ck_feature_drift_status CHECK (
        overall_status IN (
            'stable',
            'warning',
            'critical',
            'insufficient_data'
        )
    ),

    CONSTRAINT ck_feature_drift_window CHECK (
        window_start < window_end_exclusive
    ),

    CONSTRAINT ck_feature_drift_counts CHECK (
        reference_sample_count >= 0
        AND production_sample_count >= 0
        AND critical_count >= 0
        AND warning_count >= 0
        AND insufficient_data_count >= 0
    )
);

CREATE TABLE IF NOT EXISTS public.feature_drift_results (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    evaluation_id BIGINT NOT NULL
        REFERENCES public.feature_drift_evaluations(id)
        ON DELETE CASCADE,
    feature_name VARCHAR(128) NOT NULL,
    method VARCHAR(16) NOT NULL,
    status VARCHAR(32) NOT NULL,
    score DOUBLE PRECISION,
    reference_count INTEGER NOT NULL,
    current_count INTEGER NOT NULL,
    warning_threshold DOUBLE PRECISION NOT NULL,
    critical_threshold DOUBLE PRECISION NOT NULL,

    CONSTRAINT uq_feature_drift_result
        UNIQUE (evaluation_id, feature_name),

    CONSTRAINT ck_feature_drift_method
        CHECK (method IN ('psi', 'js')),

    CONSTRAINT ck_feature_drift_result_status
        CHECK (
            status IN (
                'stable',
                'warning',
                'critical',
                'insufficient_data'
            )
        ),

    CONSTRAINT ck_feature_drift_result_counts
        CHECK (
            reference_count >= 0
            AND current_count >= 0
        )
);

CREATE INDEX IF NOT EXISTS ix_feature_drift_history
ON public.feature_drift_evaluations (
    model_version,
    evaluated_at DESC
);

CREATE INDEX IF NOT EXISTS ix_feature_drift_results_evaluation
ON public.feature_drift_results (evaluation_id);

COMMIT;
