import os
import time
import logging
from datetime import date as date_cls
from typing import Generator
from dotenv import load_dotenv

load_dotenv()

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

logger = logging.getLogger(__name__)

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
MAX_COMMENTS_DAY = 200
SEARCH_RESULTS_PER_CALL = 20
MAX_VIDEOS_PER_BRAND = 50
REQUEST_DELAY = 0.15

BRAND_KEYWORDS = {
    "Nike": ["Nike review", "Nike shoes review", "Nike haul", "Nike worth it", "Nike quality"],
    "Adidas": ["Adidas review", "Adidas shoes", "Adidas haul", "Adidas worth it", "Adidas quality"],
    "Puma": ["Puma review", "Puma shoes review", "Puma haul", "Puma worth it", "Puma quality"],
}


class QuotaExhaustedError(Exception):
    pass


class YouTubeQuotaTracker:
    COSTS = {
        "search.list": 100,
        "commentThreads.list": 1,
        "videos.list": 1,
    }

    def __init__(self, daily_limit: int = 9500):
        self.daily_limit = daily_limit
        self.used = 0

    def charge(self, operation: str, n: int = 1):
        cost = self.COSTS.get(operation, 1) * n
        self.used += cost
        logger.debug(f"Quota: -{cost} ({operation}) | used={self.used}/{self.daily_limit}")
        if self.used >= self.daily_limit:
            raise QuotaExhaustedError(
                f"Estimated quota exhausted: {self.used}/{self.daily_limit}"
            )

    @property
    def remaining(self):
        return max(0, self.daily_limit - self.used)

    def can_afford(self, operation: str, n: int = 1):
        return self.remaining >= self.COSTS.get(operation, 1) * n


class YouTubeClient:
    def __init__(self, api_key: str = YOUTUBE_API_KEY, daily_quota: int = 9500):
        print("RUNNING UPDATED CODE - API KEY FIX APPLIED")
        print("API KEY BEING USED:", api_key)

        if not api_key:
            raise ValueError("YOUTUBE_API_KEY is required")

        self.api_key = api_key
        self.quota = YouTubeQuotaTracker(daily_limit=daily_quota)
        self._service = None

    @property
    def service(self):
        if self._service is None:
            self._service = build(
                "youtube",
                "v3",
                developerKey=self.api_key,
                cache_discovery=False,
            )
        return self._service
    def _get_keywords(self, brand: str) -> list[str]:
        """Generate search keywords for a brand dynamically."""
        if brand in BRAND_KEYWORDS:
            return BRAND_KEYWORDS[brand]
        # Auto-generate for unknown brands
        return [
            brand,
            f"{brand} delivery",
            f"{brand} experience",
            f"{brand} review",
            f"{brand} restaurant",
        ]
    def build_video_pool(self, brand: str, num_days: int = 30) -> list[dict]:
        """
        Search once per keyword for the brand, no date filter.
        Returns a deduplicated list of up to MAX_VIDEOS_PER_BRAND videos,
        each tagged with its publish date (YYYY-MM-DD) so comments can be
        attributed to the day the video was published rather than the day
        the comment was written.

        Cost: 1 x search.list (100 units) per keyword.
        Call this ONCE per brand before the day loop.
        """
        keywords = self._get_keywords(brand)
        seen_ids = set()
        pool = []

        for keyword in keywords:
            if not self.quota.can_afford("search.list"):
                raise QuotaExhaustedError("Not enough quota for search.list")

            try:
                resp = (
                    self.service.search()
                    .list(
                        part="snippet",
                        q=keyword,
                        type="video",
                        maxResults=SEARCH_RESULTS_PER_CALL,
                        order="relevance",
                    )
                    .execute()
                )
                self.quota.charge("search.list")
                time.sleep(REQUEST_DELAY)

            except HttpError as e:
                if e.resp.status == 403:
                    raise QuotaExhaustedError("Quota exceeded") from e
                logger.error(f"search.list error for keyword '{keyword}': {e}")
                continue

            for item in resp.get("items", []):
                vid_id = item["id"].get("videoId")
                if vid_id and vid_id not in seen_ids:
                    seen_ids.add(vid_id)
                    raw_published = item["snippet"].get("publishedAt", "")
                    # Normalise to YYYY-MM-DD (YouTube returns ISO-8601 with time)
                    video_date = raw_published[:10] if raw_published else ""
                    pool.append({
                        "video_id":    vid_id,
                        "title":       item["snippet"].get("title", ""),
                        "channel":     item["snippet"].get("channelTitle", ""),
                        "published_at": raw_published,
                        "video_date":  video_date,   # ← date key used by comment attribution
                    })

            if len(pool) >= MAX_VIDEOS_PER_BRAND:
                break

        logger.info(f"[{brand}] video pool built: {len(pool)} unique videos")
        return pool[:MAX_VIDEOS_PER_BRAND]

    def _stream_comments(self, video_id: str, max_per_video: int = 50) -> Generator[dict, None, None]:

        page_token = None
        fetched = 0

        while fetched < max_per_video:

            if not self.quota.can_afford("commentThreads.list"):
                break

            params = {
                "part": "snippet",
                "videoId": video_id,
                "maxResults": min(100, max_per_video - fetched),
                "order": "time",
                "textFormat": "plainText",
            }

            if page_token:
                params["pageToken"] = page_token

            try:
                resp = self.service.commentThreads().list(**params).execute()
                self.quota.charge("commentThreads.list")
                time.sleep(REQUEST_DELAY)

            except HttpError:
                break

            for item in resp.get("items", []):
                snip = item["snippet"]["topLevelComment"]["snippet"]
                text = snip.get("textDisplay", "").strip()

                if text:
                    yield {
                        "comment_id": item["snippet"]["topLevelComment"]["id"],
                        "text": text,
                        "published_at": snip.get("publishedAt", ""),
                        "like_count": snip.get("likeCount", 0),
                        "video_id": video_id,
                    }

                    fetched += 1

                    if fetched >= max_per_video:
                        break

            page_token = resp.get("nextPageToken")

            if not page_token:
                break

    def fetch_comments_for_brand_day(
        self,
        brand: str,
        day: date_cls,
        video_pool: list[dict],
    ) -> tuple[list[dict], int]:
        """
        Collect up to MAX_COMMENTS_DAY unique English comments for `brand` on
        `day` from the pre-built video_pool.

        Attribution strategy (v4):
          Comments are attributed to the PUBLISH DATE of the video they appear on,
          NOT the date the comment was written. This solves the near-zero comment
          problem: popular videos accumulate hundreds of comments over time, all of
          which reflect audience sentiment about that day's content.

          Only videos whose video_date matches `day` are processed in this call,
          so each day's pipeline only touches that day's videos and the comment
          volume scales with how many videos the brand published that day.

        video_pool must be built once via build_video_pool() before the day loop.
        """
        from filters import is_english, clean_text, is_spam

        date_str = str(day)

        # Only process videos published on this specific day
        day_videos = [v for v in video_pool if v.get("video_date") == date_str]

        if not day_videos:
            logger.info(f"[{brand}] {day} -> no videos published on this date")
            return [], 0

        seen_ids   = set()
        seen_texts = set()
        collected  = []

        for video in day_videos:
            if len(collected) >= MAX_COMMENTS_DAY:
                break

            # Fetch all available comments for this video (no date filter needed)
            per_video_limit = MAX_COMMENTS_DAY - len(collected)
            for raw in self._stream_comments(
                video["video_id"],
                max_per_video=per_video_limit,
            ):
                if len(collected) >= MAX_COMMENTS_DAY:
                    break

                cid  = raw["comment_id"]
                text = clean_text(raw["text"])

                if cid in seen_ids:
                    continue

                norm = text.lower()
                if norm in seen_texts:
                    continue

                if not is_english(text) or is_spam(text) or len(text) < 10:
                    continue

                seen_ids.add(cid)
                seen_texts.add(norm)

                raw["text"]  = text
                raw["brand"] = brand
                raw["date"]  = date_str   # ← video's publish date, not comment date

                collected.append(raw)

        logger.info(
            f"[{brand}] {day}: {len(day_videos)} videos → "
            f"{len(collected)} comments | quota used={self.quota.used}"
        )

        return collected, len(day_videos)

    def close(self):
        if self._service:
            self._service.close()
            self._service = None