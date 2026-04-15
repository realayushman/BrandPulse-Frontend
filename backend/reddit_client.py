"""
Reddit scraper — uses PRAW (Reddit API) to collect posts and comments
for a brand within a date range.

Strategy
────────
For each brand × date in the requested range:
  1. Search Reddit for posts mentioning the brand, filtering to posts
     created on that day (UTC).
  2. For each post, fetch the top-level comments.
  3. Store posts and their comments separately in MongoDB.

Authentication
──────────────
Requires a Reddit "script" app.  Create one at:
  https://www.reddit.com/prefs/apps

Environment variables:
  REDDIT_CLIENT_ID
  REDDIT_CLIENT_SECRET
  REDDIT_USER_AGENT   (default: "brandpulse-scraper/1.0")

No username/password needed for read-only access.

Rate limits
───────────
Reddit's public API allows ~60 requests/minute for OAuth apps.
PRAW handles back-off automatically.  We add a small explicit delay
between calls to stay well within limits.
"""
import os
import logging
import time
from datetime import datetime, date as date_cls, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

REDDIT_CLIENT_ID     = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT    = os.getenv("REDDIT_USER_AGENT", "brandpulse-scraper/1.0")

MAX_POSTS_PER_DAY    = 25   # posts to collect per brand/day
MAX_COMMENTS_PER_POST = 10  # top-level comments to keep per post
REQUEST_DELAY        = 0.5  # seconds between PRAW calls


class RedditRateLimitError(Exception):
    """Raised when Reddit API rate limit is hit."""


class RedditClient:
    def __init__(
        self,
        client_id:     str = REDDIT_CLIENT_ID,
        client_secret: str = REDDIT_CLIENT_SECRET,
        user_agent:    str = REDDIT_USER_AGENT,
    ):
        if not client_id or not client_secret:
            raise ValueError(
                "REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET are required. "
                "Create a script app at https://www.reddit.com/prefs/apps"
            )
        import praw
        self._reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )
        # Read-only mode — no login needed
        self._reddit.read_only = True
        logger.info("RedditClient initialised (read-only)")

    # ─── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _date_of(unix_ts: float) -> str:
        """Convert a UTC unix timestamp to 'YYYY-MM-DD'."""
        return datetime.utcfromtimestamp(unix_ts).strftime("%Y-%m-%d")

    @staticmethod
    def _ts_range(day: date_cls) -> tuple[float, float]:
        """Return (start_ts, end_ts) for a calendar day in UTC."""
        start = datetime(day.year, day.month, day.day, 0, 0, 0)
        end   = datetime(day.year, day.month, day.day, 23, 59, 59)
        return start.timestamp(), end.timestamp()

    # ─── Posts for One Day ────────────────────────────────────────────────────

    def get_posts_for_brand_day(
        self,
        brand: str,
        day: date_cls,
        subreddit: str = "all",
    ) -> list[dict]:
        """
        Search Reddit for posts mentioning `brand` that were submitted on `day`.

        Reddit's search API is eventually consistent and does not support exact
        date filtering natively, so we use the `before` / `after` epoch params
        via Pushshift-style search if available, else fall back to PRAW search
        with manual date filtering.

        Returns a list of post dicts.
        """
        start_ts, end_ts = self._ts_range(day)
        date_str = str(day)
        results  = []

        try:
            # PRAW search with time filter — returns recent results sorted by new
            sub = self._reddit.subreddit(subreddit)
            query = f'"{brand}"'
            for post in sub.search(
                query,
                sort="new",
                time_filter="month",   # broad window; we filter manually below
                limit=200,
            ):
                created = post.created_utc
                if created < start_ts:
                    # Posts come newest-first; once we go before start, we can stop
                    break
                if start_ts <= created <= end_ts:
                    results.append(self._post_to_dict(post, brand, date_str))
                    if len(results) >= MAX_POSTS_PER_DAY:
                        break

            time.sleep(REQUEST_DELAY)
        except Exception as e:
            logger.warning(f"Reddit search error for '{brand}' on {day}: {e}")

        logger.info(f"[Reddit][{brand}] {day} -> {len(results)} posts")
        return results

    def _post_to_dict(self, post, brand: str, date_str: str) -> dict:
        return {
            "post_id":    post.id,
            "brand":      brand,
            "date":       date_str,
            "source":     "reddit",
            "subreddit":  str(post.subreddit),
            "title":      post.title or "",
            "selftext":   (post.selftext or "")[:2000],  # cap body length
            "url":        post.url or "",
            "score":      post.score,
            "num_comments": post.num_comments,
            "published_at": datetime.utcfromtimestamp(post.created_utc).isoformat(),
            "permalink":  f"https://reddit.com{post.permalink}",
        }

    # ─── Comments for One Post ────────────────────────────────────────────────

    def get_comments_for_post(
        self,
        post_id: str,
        brand:   str,
        date_str: str,
    ) -> list[dict]:
        """
        Fetch top-level comments for a Reddit post.
        Returns up to MAX_COMMENTS_PER_POST comment dicts.
        """
        from filters import is_english, clean_text, is_spam

        try:
            submission = self._reddit.submission(id=post_id)
            # Replace MoreComments objects with a limited expansion
            submission.comments.replace_more(limit=0)
            time.sleep(REQUEST_DELAY)
        except Exception as e:
            logger.warning(f"Reddit comment fetch error for post {post_id}: {e}")
            return []

        comments = []
        for comment in submission.comments.list()[:MAX_COMMENTS_PER_POST * 3]:
            if not hasattr(comment, "body"):
                continue

            text = clean_text(comment.body or "")
            if not text or text == "[deleted]" or text == "[removed]":
                continue
            if len(text) < 10:
                continue
            if not is_english(text) or is_spam(text):
                continue

            comments.append({
                "comment_id":   f"reddit_{comment.id}",
                "brand":        brand,
                "date":         date_str,
                "source":       "reddit",
                "post_id":      post_id,
                "text":         text,
                "score":        comment.score,
                "published_at": datetime.utcfromtimestamp(
                    comment.created_utc
                ).isoformat(),
            })
            if len(comments) >= MAX_COMMENTS_PER_POST:
                break

        return comments

    # ─── Main Entry Point ─────────────────────────────────────────────────────

    def fetch_posts_and_comments_for_day(
        self,
        brand: str,
        day:   date_cls,
    ) -> tuple[list[dict], list[dict]]:
        """
        Collect posts + comments for `brand` on `day`.

        Returns:
            (posts, comments)
            - posts    : list of post dicts
            - comments : flat list of comment dicts (linked via post_id)
        """
        posts    = self.get_posts_for_brand_day(brand, day)
        all_comments: list[dict] = []
        date_str = str(day)

        for post in posts:
            comments = self.get_comments_for_post(
                post["post_id"], brand, date_str
            )
            all_comments.extend(comments)

        logger.info(
            f"[Reddit][{brand}] {day} -> "
            f"{len(posts)} posts, {len(all_comments)} comments"
        )
        return posts, all_comments

    def close(self):
        pass  # PRAW has no explicit close