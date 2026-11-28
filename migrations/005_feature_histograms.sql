BEGIN;

CREATE TABLE IF NOT EXISTS public.feature_histogram_counts (
    model_version VARCHAR(64) NOT NULL,
    observation_day DATE NOT NULL,
    feature_name VARCHAR(128) NOT NULL,
    bin_index INTEGER NOT NULL,
    count BIGINT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (
        model_version,
        observation_day,
        feature_name,
        bin_index
    ),

    CONSTRAINT ck_feature_histogram_count
        CHECK (count >= 0),

    CONSTRAINT ck_feature_histogram_bin
        CHECK (bin_index >= 0)
);

CREATE INDEX IF NOT EXISTS ix_feature_histograms_day
ON public.feature_histogram_counts (
    observation_day DESC,
    model_version
);

COMMIT;
