CREATE TABLE IF NOT EXISTS articles (
    id VARCHAR(36) PRIMARY KEY,
    title VARCHAR(512) NOT NULL,
    url TEXT NOT NULL UNIQUE,
    source VARCHAR(128) NOT NULL,
    author VARCHAR(256),
    published_at TIMESTAMPTZ NOT NULL,
    description TEXT,
    content TEXT,
    image_url TEXT,
    summary TEXT,
    sentiment_label VARCHAR(32) NOT NULL DEFAULT 'neutral',
    sentiment_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    tickers JSONB NOT NULL DEFAULT '[]'::jsonb,
    companies JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding_id VARCHAR(64),
    raw_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_hash VARCHAR(64) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_articles_published_at ON articles (published_at DESC);
CREATE INDEX IF NOT EXISTS ix_articles_source ON articles (source);
CREATE INDEX IF NOT EXISTS ix_articles_sentiment_label ON articles (sentiment_label);
CREATE INDEX IF NOT EXISTS ix_articles_tickers_gin ON articles USING gin (tickers);
