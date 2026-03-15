# db.py
from sqlalchemy import create_engine, text
import pandas as pd

DB_URL = "postgresql://postgres:root@localhost:5432/brand_01"

engine = create_engine(
    DB_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10
)

def get_brands():
    query = """
    SELECT brand_id, brand_name
    FROM brands
    ORDER BY brand_name;
    """
    return pd.read_sql(query, engine)

def get_brand_metrics(brand_id: str, days: int):
    query = text("""
        SELECT date, sentiment, mentions, shock, perception
        FROM brand_daily_metrics
        WHERE brand_id = :brand_id
          AND date >= CURRENT_DATE - (:days * INTERVAL '1 day')
        ORDER BY date ASC;
    """)
    return pd.read_sql(
        query,
        engine,
        params={"brand_id": brand_id, "days": days}
    )
