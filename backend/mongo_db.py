"""
MongoDB storage layer.

Collections:
  brand_comments   — individual comments with sentiment + optional vector
  daily_stats      — per-brand/day state machine (controls skip logic)

State machine for daily_stats.status:
  "pending"          — date registered but no comments yet
  "comments_saved"   — raw comments stored, sentiment not run
  "sentiment_done"   — all comments have sentiment labels
  "scored"           — EMA score written to Postgres
  "sealed"           — past date, fully processed, never touch again
"""

import os
import logging
from datetime import datetime, date as date_cls
from typing import Optional

from pymongo import MongoClient, ASCENDING, errors
from pymongo.collection import Collection

logger = logging.getLogger(__name__)

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB  = os.getenv("MONGO_DB",  "brand_sentiment")

TODAY_STATUS = "today"   # special: always re-processable


class DayStatus:
    PENDING        = "pending"
    COMMENTS_SAVED = "comments_saved"
    SENTIMENT_DONE = "sentiment_done"
    SCORED         = "scored"
    SEALED         = "sealed"   # past date fully done — skip everything


class MongoDB:
    def __init__(self, uri: str = MONGO_URI, db_name: str = MONGO_DB):
        self._client: Optional[MongoClient] = None
        self.uri     = uri
        self.db_name = db_name

    @property
    def client(self) -> MongoClient:
        if self._client is None:
            self._client = MongoClient(self.uri, serverSelectionTimeoutMS=5000)
        return self._client

    @property
    def db(self):
        return self.client[self.db_name]

    @property
    def comments(self) -> Collection:
        return self.db["brand_comments"]

    @property
    def daily_stats(self) -> Collection:
        return self.db["daily_stats"]

    # ─── Indexes ──────────────────────────────────────────────────────────────

    def ensure_indexes(self):
        try:
            self.comments.create_index(
                [("comment_id", ASCENDING)], unique=True, name="uniq_comment_id"
            )
            self.comments.create_index(
                [("brand", ASCENDING), ("date", ASCENDING)], name="brand_date"
            )
            self.comments.create_index(
                [("brand", ASCENDING), ("date", ASCENDING), ("sentiment", ASCENDING)],
                name="brand_date_sentiment",
            )
            # For vector search (if Atlas or Qdrant not used, this is a plain index)
            self.comments.create_index(
                [("brand", ASCENDING), ("date", ASCENDING), ("embedding_done", ASCENDING)],
                name="brand_date_embedding",
            )
            self.daily_stats.create_index(
                [("brand", ASCENDING), ("date", ASCENDING)],
                unique=True,
                name="uniq_brand_date",
            )
            logger.info("MongoDB indexes ensured")
        except errors.OperationFailure as e:
            logger.warning(f"Index warning (may already exist): {e}")

    # ─── Day Status (the skip logic) ──────────────────────────────────────────

    def get_day_status(self, brand: str, date_str: str) -> Optional[str]:
        """Return current processing status for a brand/date, or None if unknown."""
        doc = self.daily_stats.find_one(
            {"brand": brand, "date": date_str},
            {"status": 1}
        )
        return doc["status"] if doc else None

    def set_day_status(self, brand: str, date_str: str, status: str, **extra):
        """Upsert the processing status for a brand/date."""
        self.daily_stats.update_one(
            {"brand": brand, "date": date_str},
            {"$set": {"brand": brand, "date": date_str, "status": status,
                      "updated_at": datetime.utcnow(), **extra}},
            upsert=True,
        )

    def should_extract(self, brand: str, date_str: str, is_today: bool) -> bool:
        """
        True if we should run YouTube extraction for this brand/date.

        Rules:
          - today: always extract (day is still live)
          - past date with status >= comments_saved: skip (sealed data)
        """
        if is_today:
            return True
        status = self.get_day_status(brand, date_str)
        return status is None or status == DayStatus.PENDING

    def should_run_sentiment(self, brand: str, date_str: str, is_today: bool) -> bool:
        """
        True if sentiment analysis should run for this brand/date.

        For today: run if there are any comments without sentiment.
        For past:  run only if status < sentiment_done.
        """
        status = self.get_day_status(brand, date_str)
        if status in (DayStatus.SENTIMENT_DONE, DayStatus.SCORED, DayStatus.SEALED):
            if not is_today:
                return False
        # Even for those statuses, if today, check for unseen comments
        unprocessed = self.comments.count_documents(
            {"brand": brand, "date": date_str, "sentiment": None}
        )
        return unprocessed > 0

    def should_compute_score(self, brand: str, date_str: str, is_today: bool) -> bool:
        """Always recompute score for today. For past, only if not yet scored."""
        if is_today:
            return True
        status = self.get_day_status(brand, date_str)
        return status not in (DayStatus.SCORED, DayStatus.SEALED)

    def seal_day(self, brand: str, date_str: str):
        """Mark a past date as permanently sealed — never process again."""
        self.set_day_status(brand, date_str, DayStatus.SEALED)

    # ─── Comment CRUD ─────────────────────────────────────────────────────────

    def save_comments(self, comments: list[dict]) -> int:
        """
        Bulk-insert comments, skipping duplicates.
        Returns number of newly inserted documents.
        """
        if not comments:
            return 0

        inserted = 0
        for c in comments:
            try:
                self.comments.insert_one({
                    "brand":         c["brand"],
                    "date":          c["date"],
                    "comment_id":    c["comment_id"],
                    "comment":       c["text"],
                    "sentiment":     None,
                    "embedding":     None,   # filled by embedding pipeline
                    "embedding_done": False,
                    "published_at":  c.get("published_at", ""),
                    "video_id":      c.get("video_id", ""),
                    "created_at":    datetime.utcnow(),
                })
                inserted += 1
            except errors.DuplicateKeyError:
                pass   # already exists from a previous run

        logger.debug(f"Inserted {inserted}/{len(comments)} comments (rest already existed)")
        return inserted

    def get_unsentimentalized_comments(self, brand: str, date_str: str) -> list[dict]:
        """All comments for brand/date that still need sentiment scoring."""
        return list(self.comments.find(
            {"brand": brand, "date": date_str, "sentiment": None},
            {"_id": 1, "comment": 1}
        ))

    def get_unembedded_comments(self, brand: str, date_str: str) -> list[dict]:
        """All comments for brand/date that still need vector embedding."""
        return list(self.comments.find(
            {"brand": brand, "date": date_str, "embedding_done": False},
            {"_id": 1, "comment": 1}
        ))

    def update_sentiments(self, updates: list[tuple]):
        """
        Bulk-update sentiment scores.
        updates: list of (_id, sentiment_int) tuples
        """
        from pymongo import UpdateOne
        ops = [
            UpdateOne({"_id": _id}, {"$set": {"sentiment": sentiment}})
            for _id, sentiment in updates
        ]
        if ops:
            res = self.comments.bulk_write(ops, ordered=False)
            logger.debug(f"Updated {res.modified_count} sentiment labels")

    def update_embeddings(self, updates: list[tuple]):
        """
        Bulk-update vector embeddings.
        updates: list of (_id, embedding_list) tuples
        """
        from pymongo import UpdateOne
        ops = [
            UpdateOne({"_id": _id}, {"$set": {"embedding": emb, "embedding_done": True}})
            for _id, emb in updates
        ]
        if ops:
            res = self.comments.bulk_write(ops, ordered=False)
            logger.debug(f"Updated {res.modified_count} embeddings")

    # ─── Query helpers ────────────────────────────────────────────────────────

    def get_comments_for_range(
        self,
        brand: str,
        start_date: str,
        end_date: str,
        sentiment_filter: Optional[int] = None,
    ) -> list[dict]:
        query: dict = {
            "brand": brand,
            "date":  {"$gte": start_date, "$lte": end_date},
        }
        if sentiment_filter is not None:
            query["sentiment"] = sentiment_filter
        return list(self.comments.find(
            query,
            {"_id": 0, "comment": 1, "date": 1, "sentiment": 1, "embedding": 1}
        ))

    def get_comments_grouped_by_day(
        self, brand: str, start_date: str, end_date: str
    ) -> dict[str, list[dict]]:
        comments = self.get_comments_for_range(brand, start_date, end_date)
        grouped: dict[str, list[dict]] = {}
        for c in comments:
            grouped.setdefault(c["date"], []).append(c)
        return grouped

    def get_sentiment_counts_by_day(
        self, brand: str, start_date: str, end_date: str
    ) -> dict[str, dict]:
        """
        Aggregate {date: {positive: N, negative: N, neutral: N}} for a brand/range.
        """
        pipeline = [
            {"$match": {
                "brand":     brand,
                "date":      {"$gte": start_date, "$lte": end_date},
                "sentiment": {"$ne": None},
            }},
            {"$group": {
                "_id":   {"date": "$date", "sentiment": "$sentiment"},
                "count": {"$sum": 1},
            }},
        ]
        counts: dict[str, dict] = {}
        for r in self.comments.aggregate(pipeline):
            date = r["_id"]["date"]
            s    = r["_id"]["sentiment"]
            counts.setdefault(date, {"positive": 0, "negative": 0, "neutral": 0})
            if s == 1:   counts[date]["positive"] += r["count"]
            elif s == 0: counts[date]["negative"] += r["count"]
            elif s == 2: counts[date]["neutral"]  += r["count"]
        return counts

    def get_comments_with_embeddings(
        self, brand: str, start_date: str, end_date: str, sentiment_filter: Optional[int] = None
    ) -> list[dict]:
        """Fetch comments that have embeddings (for clustering)."""
        query: dict = {
            "brand":          brand,
            "date":           {"$gte": start_date, "$lte": end_date},
            "embedding_done": True,
        }
        if sentiment_filter is not None:
            query["sentiment"] = sentiment_filter
        return list(self.comments.find(
            query,
            {"_id": 0, "comment": 1, "date": 1, "sentiment": 1, "embedding": 1}
        ))

    def close(self):
        if self._client:
            self._client.close()
            self._client = None


    # ─── Reddit Storage ───────────────────────────────────────────────────────

    @property
    def reddit_posts(self) -> "Collection":
        return self.db["reddit_posts"]

    @property
    def reddit_comments(self) -> "Collection":
        return self.db["reddit_comments"]

    def ensure_reddit_indexes(self):
        """Create indexes for Reddit collections (called from startup)."""
        try:
            self.reddit_posts.create_index(
                [("post_id", ASCENDING)], unique=True, name="uniq_reddit_post_id"
            )
            self.reddit_posts.create_index(
                [("brand", ASCENDING), ("date", ASCENDING)], name="reddit_brand_date"
            )
            self.reddit_comments.create_index(
                [("comment_id", ASCENDING)], unique=True, name="uniq_reddit_comment_id"
            )
            self.reddit_comments.create_index(
                [("brand", ASCENDING), ("date", ASCENDING)], name="reddit_comment_brand_date"
            )
            logger.info("Reddit indexes ensured")
        except errors.OperationFailure as e:
            logger.warning(f"Reddit index warning: {e}")

    def save_reddit_posts(self, posts: list[dict]) -> int:
        """Bulk-insert Reddit posts, skipping duplicates. Returns inserted count."""
        if not posts:
            return 0
        inserted = 0
        for p in posts:
            try:
                self.reddit_posts.insert_one({
                    **p,
                    "sentiment":      None,
                    "embedding":      None,
                    "embedding_done": False,
                    "created_at":     datetime.utcnow(),
                })
                inserted += 1
            except errors.DuplicateKeyError:
                pass
        logger.debug(f"Reddit posts: inserted {inserted}/{len(posts)}")
        return inserted

    def save_reddit_comments(self, comments: list[dict]) -> int:
        """Bulk-insert Reddit comments, skipping duplicates. Returns inserted count."""
        if not comments:
            return 0
        inserted = 0
        for c in comments:
            try:
                self.reddit_comments.insert_one({
                    **c,
                    "sentiment":      None,
                    "embedding":      None,
                    "embedding_done": False,
                    "created_at":     datetime.utcnow(),
                })
                inserted += 1
            except errors.DuplicateKeyError:
                pass
        logger.debug(f"Reddit comments: inserted {inserted}/{len(comments)}")
        return inserted

    def get_reddit_posts_for_range(
        self, brand: str, start_date: str, end_date: str
    ) -> list[dict]:
        return list(self.reddit_posts.find(
            {"brand": brand, "date": {"$gte": start_date, "$lte": end_date}},
            {"_id": 0},
        ))

    def get_reddit_comments_for_range(
        self, brand: str, start_date: str, end_date: str
    ) -> list[dict]:
        return list(self.reddit_comments.find(
            {"brand": brand, "date": {"$gte": start_date, "$lte": end_date}},
            {"_id": 0},
        ))

    def get_unsentimentalized_reddit_comments(
        self, brand: str, date_str: str
    ) -> list[dict]:
        return list(self.reddit_comments.find(
            {"brand": brand, "date": date_str, "sentiment": None},
            {"_id": 1, "comment_id": 1, "text": 1},
        ))

    def update_reddit_sentiments(self, updates: list[tuple]):
        """updates: list of (_id, sentiment_int) tuples"""
        from pymongo import UpdateOne
        ops = [
            UpdateOne({"_id": _id}, {"$set": {"sentiment": sentiment}})
            for _id, sentiment in updates
        ]
        if ops:
            self.reddit_comments.bulk_write(ops, ordered=False)
