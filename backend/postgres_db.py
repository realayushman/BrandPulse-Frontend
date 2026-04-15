"""
PostgreSQL storage for final sentiment scores.
Schema:
  brand_sentiment_scores (brand, date, sentiment_score, created_at)
"""

import os
import logging
from datetime import datetime
from contextlib import contextmanager
from typing import Optional
import psycopg2
import psycopg2.extras
from psycopg2.pool import ThreadedConnectionPool

logger = logging.getLogger(__name__)

PG_DSN = os.getenv(
    "POSTGRES_DSN",
    "host=localhost dbname=brand_sentiment user=postgres password=postgres",
)
POOL_MIN = 1
POOL_MAX = 10

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS brand_sentiment_scores (
    id          SERIAL PRIMARY KEY,
    brand       VARCHAR(255) NOT NULL,
    date        DATE NOT NULL,
    sentiment_score DOUBLE PRECISION NOT NULL,
    created_at  TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    UNIQUE (brand, date)
);

CREATE INDEX IF NOT EXISTS idx_brand_date
    ON brand_sentiment_scores (brand, date);

CREATE INDEX IF NOT EXISTS idx_brand
    ON brand_sentiment_scores (brand);
"""


class PostgresDB:
    def __init__(self, dsn: str = PG_DSN):
        self.dsn = dsn
        self._pool: Optional[ThreadedConnectionPool] = None

    def _get_pool(self) -> ThreadedConnectionPool:
        if self._pool is None:
            self._pool = ThreadedConnectionPool(POOL_MIN, POOL_MAX, dsn=self.dsn)
        return self._pool

    @contextmanager
    def connection(self):
        pool = self._get_pool()
        conn = pool.getconn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            pool.putconn(conn)

    def ensure_schema(self):
        """Create tables and indexes if they don't exist."""
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(CREATE_TABLE_SQL)
        logger.info("PostgreSQL schema ensured")

    def upsert_score(self, brand: str, date: str, sentiment_score: float):
        """Insert or update a sentiment score for a brand/date."""
        sql = """
        INSERT INTO brand_sentiment_scores (brand, date, sentiment_score)
        VALUES (%s, %s, %s)
        ON CONFLICT (brand, date)
        DO UPDATE SET
            sentiment_score = EXCLUDED.sentiment_score,
            created_at = NOW()
        """
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (brand, date, sentiment_score))

    def upsert_scores_bulk(self, records: list[tuple[str, str, float]]):
        """
        Bulk upsert sentiment scores.
        records: list of (brand, date, sentiment_score)
        """
        if not records:
            return

        sql = """
        INSERT INTO brand_sentiment_scores (brand, date, sentiment_score)
        VALUES %s
        ON CONFLICT (brand, date)
        DO UPDATE SET
            sentiment_score = EXCLUDED.sentiment_score,
            created_at = NOW()
        """
        with self.connection() as conn:
            with conn.cursor() as cur:
                psycopg2.extras.execute_values(cur, sql, records)

        logger.info(f"Upserted {len(records)} sentiment scores")

    def get_scores(
        self,
        brands: list[str],
        start_date: str,
        end_date: str,
    ) -> list[dict]:
        """
        Fetch sentiment scores for multiple brands within a date range.
        Returns list of {brand, date, sentiment_score} dicts.
        """
        sql = """
        SELECT brand, date::text, sentiment_score
        FROM brand_sentiment_scores
        WHERE brand = ANY(%s)
          AND date >= %s::date
          AND date <= %s::date
        ORDER BY brand, date
        """
        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, (brands, start_date, end_date))
                return [dict(row) for row in cur.fetchall()]

    def get_scores_for_brand(
        self, brand: str, start_date: str, end_date: str
    ) -> dict[str, float]:
        """Return {date: score} dict for a single brand."""
        results = self.get_scores([brand], start_date, end_date)
        return {r["date"]: r["sentiment_score"] for r in results}

    def get_latest_score(self, brand: str) -> Optional[tuple[str, float]]:
        """Get the most recent sentiment score for a brand."""
        sql = """
        SELECT date::text, sentiment_score
        FROM brand_sentiment_scores
        WHERE brand = %s
        ORDER BY date DESC
        LIMIT 1
        """
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (brand,))
                row = cur.fetchone()
                return tuple(row) if row else None

    def close(self):
        if self._pool:
            self._pool.closeall()
            self._pool = None
