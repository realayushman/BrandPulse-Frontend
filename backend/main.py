"""
FastAPI application — BrandPulse v3

Pipeline changes vs v2:
  - YouTube uses video-pool strategy (7-day window, comments filtered to target day)
  - Reddit posts + comments scraped for the full requested date range
  - Reddit comments run through the same sentiment pipeline as YouTube comments
  - All other v2 behaviour preserved (skip logic, EMA scoring, embeddings)
"""

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timedelta, date as date_cls
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, validator

from youtube_client import YouTubeClient, QuotaExhaustedError


from filters import filter_comments
from mongo_db import MongoDB, DayStatus
from sentiment import SentimentClient
from scoring import compute_scores_for_brand, detect_spikes
from postgres_db import PostgresDB
from embeddings import EmbeddingClient
from analysis import run_analysis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

try:
    from reddit_client import RedditClient
except ImportError:
    RedditClient = None
    logger.info("praw not installed — Reddit disabled")

app = FastAPI(title="BrandPulse API", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Shared clients ───────────────────────────────────────────────────────────
mongo     = MongoDB()
postgres  = PostgresDB()
sentiment = SentimentClient()
embedder  = EmbeddingClient()
try:
    reddit = RedditClient()
except ValueError:
    reddit = None
    logger.info("Reddit credentials not set — running YouTube-only mode")


active_connections: dict[str, WebSocket] = {}
task_progress: dict[str, dict] = {}      # last event per task_id (kept for compat)
task_history:  dict[str, list] = {}      # full ordered event log per task_id

# ─── Models ───────────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    brand_name:      str
    competitors:     list[str] = []
    num_days:        int = 14
    include_reddit:  bool = False   # opt-out flag; True by default

    @validator("brand_name")
    def not_empty(cls, v):
        if not v.strip():
            raise ValueError("brand_name required")
        return v.strip()

    @validator("num_days")
    def in_range(cls, v):
        if not 1 <= v <= 90:
            raise ValueError("num_days must be 1-90")
        return v


class ScoresRequest(BaseModel):
    brands:     list[str]
    start_date: str
    end_date:   str


class AnalyseRequest(BaseModel):
    brand_name:  str
    competitors: list[str] = []
    start_date:  str
    end_date:    str


# ─── WebSocket helpers ────────────────────────────────────────────────────────

async def emit(task_id: str, stage: str, message: str, data: dict = None):
    payload = {
        "task_id":   task_id,
        "stage":     stage,
        "message":   message,
        "data":      data or {},
        "timestamp": datetime.utcnow().isoformat(),
    }
    task_progress[task_id] = payload
    task_history.setdefault(task_id, []).append(payload)
    ws = active_connections.get(task_id)
    if ws:
        try:
            await ws.send_text(json.dumps(payload))
        except Exception:
            pass


# ─── Reddit sub-pipeline ──────────────────────────────────────────────────────

async def run_reddit_pipeline(
    task_id: str,
    brand:   str,
    dates:   list[date_cls],
    reddit
):
    """
    Scrape Reddit posts + comments for each date, then run sentiment on comments.
    Errors are caught per-day so a Reddit failure never blocks YouTube scoring.
    """
    label = brand.upper()

    for day in dates:
        date_str = str(day)
        try:
            await emit(
                task_id, "reddit_extracting",
                f"[Reddit] {label}: fetching posts for {date_str}",
                {"brand": brand, "date": date_str},
            )

            posts, comments = reddit.fetch_posts_and_comments_for_day(brand, day)

            inserted_posts    = mongo.save_reddit_posts(posts)
            inserted_comments = mongo.save_reddit_comments(comments)

            await emit(
                task_id, "reddit_saved",
                f"[Reddit] {label}: {inserted_posts} posts, "
                f"{inserted_comments} comments saved for {date_str}",
                {
                    "brand":    brand,
                    "date":     date_str,
                    "posts":    inserted_posts,
                    "comments": inserted_comments,
                },
            )

            # Sentiment on Reddit comments
            unscored = mongo.get_unsentimentalized_reddit_comments(brand, date_str)
            if unscored:
                await emit(
                    task_id, "reddit_sentiment",
                    f"[Reddit] {label}: scoring {len(unscored)} comments for {date_str}",
                    {"brand": brand, "date": date_str},
                )
                # Reuse the same sentiment client — convert to standard format
                sentiment_input = [
                    {"_id": c["_id"], "comment": c["text"]}
                    for c in unscored
                ]
                updates = sentiment.analyze_comments(sentiment_input)
                mongo.update_reddit_sentiments(updates)

        except Exception as e:
            logger.warning(f"[Reddit][{brand}] {date_str} error: {e}")
            await emit(task_id, "reddit_warning",
                       f"[Reddit] {label}: skipped {date_str} ({e})",
                       {"brand": brand, "date": date_str})


# ─── Main Pipeline ────────────────────────────────────────────────────────────

async def run_pipeline(task_id: str, req: SearchRequest):
    """
    Incremental ETL pipeline.

    For each brand x date:
      Level 1 — YouTube extract  : video-pool strategy (7-day window)
      Level 2 — sentiment        : YouTube comments
      Level 3 — embeddings
      Level 4 — EMA score
      Reddit  — posts + comments + sentiment (parallel per brand)
    """
    all_brands = [req.brand_name] + req.competitors
    today      = date_cls.today()
    dates      = [today - timedelta(days=i) for i in range(req.num_days - 1, -1, -1)]

    try:
        youtube = YouTubeClient()
    except ValueError as e:
        await emit(task_id, "error", str(e))
        return

    for brand in all_brands:
        label = brand.upper()
        await emit(task_id, "extracting_data",
               f"📡 {label}: building video pool...",
               {"brand": brand})
        try:
            video_pool = youtube.build_video_pool(brand)
        except QuotaExhaustedError as e:
            await emit(task_id, "quota_warning", str(e), {"brand": brand})
            continue
            # ── YouTube pipeline ──────────────────────────────────────────────────
        for day in dates:
            date_str = str(day)
            is_today = (day == today)

            # LEVEL 1: EXTRACTION
            if mongo.should_extract(brand, date_str, is_today):
                await emit(
                    task_id, "extracting_data",
                    f"📡 {label}: fetching {date_str}"
                    f"{'  (today — live)' if is_today else ''}",
                    {"brand": brand, "date": date_str, "is_today": is_today},
                )
                try:
                    raw, n_videos = youtube.fetch_comments_for_brand_day(brand, day, video_pool)
                except QuotaExhaustedError as e:
                    await emit(task_id, "quota_warning",
                               f"YouTube quota low — stopping for {label}",
                               {"brand": brand})
                    logger.warning(str(e))
                    break

                filtered = filter_comments(raw)
                inserted = mongo.save_comments(filtered)

                mongo.set_day_status(brand, date_str, DayStatus.COMMENTS_SAVED,
                                     total_videos=n_videos, unique_comments=inserted)

                await emit(
                    task_id, "saving_data",
                    f"💾 {label}: saved {inserted} new comments for {date_str}",
                    {"brand": brand, "date": date_str, "inserted": inserted},
                )
            else:
                logger.info(f"[{brand}] {date_str} extraction skipped (sealed)")

            # LEVEL 2: SENTIMENT
            if mongo.should_run_sentiment(brand, date_str, is_today):
                await emit(
                    task_id, "sentiment_analysis",
                    f"🧠 {label}: scoring sentiment for {date_str}",
                    {"brand": brand, "date": date_str},
                )
                unscored = mongo.get_unsentimentalized_comments(brand, date_str)
                if unscored:
                    updates = sentiment.analyze_comments(unscored)
                    mongo.update_sentiments(updates)
                if not is_today:
                    mongo.set_day_status(brand, date_str, DayStatus.SENTIMENT_DONE)

            # LEVEL 3: EMBEDDINGS
            unembedded = mongo.get_unembedded_comments(brand, date_str)
            if unembedded:
                await emit(
                    task_id, "embedding",
                    f"🔢 {label}: embedding {len(unembedded)} comments for {date_str}",
                    {"brand": brand, "date": date_str, "count": len(unembedded)},
                )
                emb_updates = embedder.embed_comments(unembedded)
                mongo.update_embeddings(emb_updates)

        # LEVEL 4: EMA SCORING (across full range for this brand)
        await emit(task_id, "scoring",
                   f"📈 {label}: computing EMA scores...",
                   {"brand": brand})

        all_date_strs    = [str(d) for d in dates]
        start_str, end_str = all_date_strs[0], all_date_strs[-1]
        sentiment_counts = mongo.get_sentiment_counts_by_day(brand, start_str, end_str)
        ema_scores       = compute_scores_for_brand(sentiment_counts, all_date_strs)

        postgres.upsert_scores_bulk([
            (brand, d, s) for d, s in ema_scores.items()
        ])

        for day in dates:
            if day < today:
                mongo.seal_day(brand, str(day))

        logger.info(f"[{brand}] YouTube pipeline complete | quota used: {youtube.quota.used}")

        # ── Reddit pipeline ───────────────────────────────────────────────────
        if req.include_reddit and reddit is not None:
            await emit(task_id, "reddit_start",
                       f"🔴 {label}: starting Reddit scrape...",
                       {"brand": brand})
            await run_reddit_pipeline(task_id, brand, dates, reddit)

    await emit(task_id, "visualization_ready",
               "✅ All brands processed — graph ready!",
               {"brands": all_brands})

    # Hold history briefly for any late-connecting WebSocket, then free memory
    await asyncio.sleep(600)
    task_history.pop(task_id, None)
    task_progress.pop(task_id, None)

# ─── WebSocket ────────────────────────────────────────────────────────────────

@app.websocket("/ws/{task_id}")
async def ws_endpoint(websocket: WebSocket, task_id: str):
    await websocket.accept()
    active_connections[task_id] = websocket

    # Replay any events that fired before the WebSocket connected
    missed = task_history.get(task_id, [])
    for event in missed:
        try:
            await websocket.send_text(json.dumps(event))
        except Exception:
            break

    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        active_connections.pop(task_id, None)


# ─── REST endpoints ───────────────────────────────────────────────────────────

@app.post("/api/search")
async def start_search(req: SearchRequest, bg: BackgroundTasks):
    task_id = str(uuid.uuid4())
    bg.add_task(run_pipeline, task_id, req)
    return {"task_id": task_id, "status": "started"}


@app.post("/api/scores")
async def get_scores(req: ScoresRequest):
    if not req.brands:
        raise HTTPException(400, "brands required")

    rows = postgres.get_scores(req.brands, req.start_date, req.end_date)
    brand_data = {b: {} for b in req.brands}
    for r in rows:
        brand_data[r["brand"]][r["date"]] = r["sentiment_score"]

    start = date_cls.fromisoformat(req.start_date)
    end   = date_cls.fromisoformat(req.end_date)
    dates, cur = [], start
    while cur <= end:
        dates.append(str(cur))
        cur += timedelta(days=1)

    series = [
        {
            "brand": b,
            "data":  [{"date": d, "score": brand_data[b].get(d)} for d in dates],
        }
        for b in req.brands
    ]
    return {"dates": dates, "series": series}


@app.post("/api/analyse")
async def analyse(req: AnalyseRequest):
    all_brands = [req.brand_name] + req.competitors
    results    = {}

    for brand in all_brands:
        comments_all    = mongo.get_comments_for_range(brand, req.start_date, req.end_date)
        comments_by_day = mongo.get_comments_grouped_by_day(brand, req.start_date, req.end_date)
        scores          = postgres.get_scores_for_brand(brand, req.start_date, req.end_date)
        spikes          = detect_spikes(scores)

        # Include Reddit comments in analysis
        reddit_comments = mongo.get_reddit_comments_for_range(
            brand, req.start_date, req.end_date
        )

        results[brand] = run_analysis(
            brand=brand,
            comments_all=comments_all + reddit_comments,
            comments_by_day=comments_by_day,
            scores=scores,
            spike_events=spikes,
            start_date=req.start_date,
            end_date=req.end_date,
        )

    return {"results": results}


@app.get("/api/reddit/posts")
async def get_reddit_posts(brand: str, start_date: str, end_date: str):
    """Return raw Reddit posts for a brand/range (for frontend display)."""
    posts = mongo.get_reddit_posts_for_range(brand, start_date, end_date)
    return {"brand": brand, "posts": posts}


@app.get("/api/reddit/comments")
async def get_reddit_comments(brand: str, start_date: str, end_date: str):
    """Return Reddit comments for a brand/range."""
    comments = mongo.get_reddit_comments_for_range(brand, start_date, end_date)
    return {"brand": brand, "comments": comments}


@app.get("/api/health")
async def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}


# ─── Startup / shutdown ───────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    mongo.ensure_indexes()
    mongo.ensure_reddit_indexes()
    postgres.ensure_schema()
    logger.info("BrandPulse API v3 started")


@app.on_event("shutdown")
async def shutdown():
    mongo.close()
    postgres.close()
    sentiment.close()
    embedder.close()

if os.path.exists("/frontend"):
    app.mount("/", StaticFiles(directory="/frontend", html=True), name="static")