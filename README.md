# BrandPulse — YouTube Sentiment Intelligence System

Real-time multi-brand sentiment tracking powered by YouTube comments, with EMA scoring, word clouds, spike detection, and LLM-powered explanations.

---

## Architecture

```
frontend/index.html          ← Single-page dashboard
backend/
  main.py                    ← FastAPI app + WebSocket + REST endpoints
  youtube_client.py          ← YouTube Data API v3 (search + comments)
  filters.py                 ← Language detection, spam filtering, deduplication
  mongo_db.py                ← MongoDB: brand_comments + daily_stats
  sentiment.py               ← External sentiment API with retry/fallback
  scoring.py                 ← Daily score + EMA smoothing + spike detection
  postgres_db.py             ← PostgreSQL: brand_sentiment_scores
  analysis.py                ← Word clouds + LLM explanation via Claude API
  requirements.txt
  Dockerfile
docker-compose.yml           ← MongoDB + PostgreSQL + API
schema.sql                   ← PostgreSQL DDL
.env.example
```

---

## Quick Start (Docker)

### 1. Prerequisites
- Docker + Docker Compose
- YouTube Data API v3 key → [console.cloud.google.com](https://console.cloud.google.com)
- (Optional) Anthropic API key for LLM explanations

### 2. Setup

```bash
git clone <repo>
cd brand_sentiment

# Configure environment
cp .env.example .env
# Edit .env: add YOUTUBE_API_KEY (and optionally ANTHROPIC_API_KEY)

# Start all services
docker compose up -d

# Check health
curl http://localhost:8000/api/health
```

### 3. Open the Dashboard

Open `frontend/index.html` in your browser, or visit `http://localhost:8000` (the API also serves the frontend).

---

## Manual Setup (No Docker)

### MongoDB
```bash
# Install MongoDB 7.0
# Start: mongod --dbpath /data/db
# Indexes created automatically on first API startup
```

### PostgreSQL
```bash
createdb brand_sentiment
psql -U postgres -d brand_sentiment -f schema.sql
```

### Python Backend
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Set environment variables
export YOUTUBE_API_KEY=...
export MONGO_URI=mongodb://localhost:27017
export POSTGRES_DSN="host=localhost dbname=brand_sentiment user=postgres password=postgres"

uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

---

## API Reference

### `POST /api/search`
Start the extraction pipeline.
```json
{
  "brand_name": "Apple",
  "competitors": ["Samsung", "Google"],
  "num_days": 14
}
```
Returns: `{ "task_id": "uuid" }`

Connect WebSocket at `ws://localhost:8000/ws/{task_id}` for live progress.

### `WS /ws/{task_id}`
Real-time progress updates:
```json
{
  "stage": "extracting_data | saving_data | sentiment_analysis | scoring | visualization_ready | error",
  "message": "Human-readable status",
  "data": {}
}
```

### `POST /api/scores`
Get sentiment scores for charting.
```json
{
  "brands": ["Apple", "Samsung"],
  "start_date": "2024-01-01",
  "end_date": "2024-01-31"
}
```

### `POST /api/analyse`
Run deep analysis on a date range.
```json
{
  "brand_name": "Apple",
  "competitors": ["Samsung"],
  "start_date": "2024-01-10",
  "end_date": "2024-01-20"
}
```

---

## Data Pipeline

```
YouTube API
  │ search videos by brand + date
  │ paginate comments
  ▼
filters.py
  │ language detection (English only)
  │ spam removal
  │ deduplication
  ▼
MongoDB (brand_comments)
  │ unique index on comment_id
  │ skip existing dates
  ▼
Sentiment API (51.21.162.129:5000)
  │ batch size: 32 comments
  │ retry: 3× with exponential backoff
  │ fallback: skip batch, continue
  ▼
scoring.py
  │ daily_score = (pos - neg) / (pos + neg)
  │ ema = 0.2 × today + 0.8 × prev
  ▼
PostgreSQL (brand_sentiment_scores)
  │ upsert per brand/date
  ▼
Frontend Chart + Analysis
```

---

## Sentiment Labels
- `1` = Positive
- `0` = Negative  
- `2` = Neutral (excluded from scoring)

---

## Scoring Formula

**Daily Score:**
```
score = (positive - negative) / (positive + negative)
Range: [-1.0, +1.0]
```

**EMA Smoothing (α = 0.2):**
```
ema_today = 0.2 × score_today + 0.8 × ema_yesterday
```

**Spike Detection:**  
Change ≥ 0.15 vs 3-day rolling baseline triggers a spike/drop event.

---

## YouTube API Quota Notes

- YouTube Data API v3 has a **10,000 unit/day** free quota
- `search.list` costs **100 units** per call
- `commentThreads.list` costs **1 unit** per call
- For 3 brands × 14 days × 20 videos: ~8,400 units/day
- Consider requesting quota increase for production use

---

## MongoDB Collections

**brand_comments**
```json
{
  "brand": "Apple",
  "date": "2024-01-15",
  "comment_id": "yt_comment_id",
  "comment": "The new MacBook is incredible...",
  "sentiment": 1,
  "published_at": "2024-01-15T14:23:00Z",
  "video_id": "abc123",
  "created_at": "2024-01-16T00:00:00Z"
}
```

**daily_stats**
```json
{
  "brand": "Apple",
  "date": "2024-01-15",
  "total_mentions": 47,
  "unique_mentions": 38,
  "processed": true
}
```

---

## Troubleshooting

**YouTube quota exceeded**: The system will stop with an error. Wait 24h or use a different API key.

**Sentiment API timeout**: Automatically retries 3× with exponential backoff. Failed batches are skipped; the pipeline continues with remaining comments.

**No scores showing**: Ensure the pipeline completed (`visualization_ready` stage). Scores only appear after sentiment analysis.

**LLM explanations not working**: Add `ANTHROPIC_API_KEY` to `.env`. Falls back to rule-based explanations automatically.
