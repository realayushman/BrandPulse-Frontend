-- Brand Sentiment PostgreSQL Schema
-- Run: psql -U postgres -d brand_sentiment -f schema.sql

-- ─── Sentiment Scores ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS brand_sentiment_scores (
    id              SERIAL PRIMARY KEY,
    brand           VARCHAR(255) NOT NULL,
    date            DATE NOT NULL,
    sentiment_score DOUBLE PRECISION NOT NULL,
    created_at      TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    UNIQUE (brand, date)
);

CREATE INDEX IF NOT EXISTS idx_bss_brand_date
    ON brand_sentiment_scores (brand, date);

CREATE INDEX IF NOT EXISTS idx_bss_brand
    ON brand_sentiment_scores (brand);

-- ─── Optional: Pipeline Audit Log ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id          SERIAL PRIMARY KEY,
    task_id     UUID NOT NULL,
    brand       VARCHAR(255) NOT NULL,
    run_date    DATE NOT NULL,
    status      VARCHAR(50) NOT NULL DEFAULT 'started',
    started_at  TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    finished_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX IF NOT EXISTS idx_pr_task ON pipeline_runs (task_id);
CREATE INDEX IF NOT EXISTS idx_pr_brand ON pipeline_runs (brand, run_date);
