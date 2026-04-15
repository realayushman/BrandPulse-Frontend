"""
Analysis engine — word clouds, spike detection, LLM summaries via Groq.

Key change from v1:
  Instead of dumping raw comments into the LLM, we:
    1. Cluster embedded comments into themes (e.g. 5 clusters per sentiment)
    2. Pick the single most-representative comment per cluster
    3. Send ~10 curated lines to Groq — cheap, fast, high signal

Falls back to frequency-based word selection if no embeddings available.
Falls back to rule-based text if Groq fails.
"""

import os
import re
import logging
import time
from collections import Counter
from typing import Optional

import requests

from embeddings import cluster_comments

logger = logging.getLogger(__name__)

GROQ_API_KEY  = os.getenv("GROQ_API_KEY",  "")
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL    = os.getenv("GROQ_MODEL", "llama3-8b-8192")   # fast + free-tier friendly

STOPWORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","it","this","that","was","are","be","have","has","had",
    "do","does","did","will","would","could","should","may","might","shall",
    "can","not","no","so","if","as","i","you","he","she","we","they","me",
    "him","her","us","them","my","your","his","our","their","what","which",
    "who","when","where","why","how","all","each","every","both","few","more",
    "most","other","some","such","than","then","there","these","those","very",
    "just","also","about","up","out","like","get","got","s","t","re","ve",
    "ll","d","m","im","ive","its","its","they","been","being","were","into",
}


def tokenize(text: str) -> list[str]:
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    return [w for w in words if w not in STOPWORDS]


# ─── Word Cloud ───────────────────────────────────────────────────────────────

def build_word_frequencies(
    comments: list[dict],
    sentiment_filter: int,
    top_n: int = 80,
) -> list[dict]:
    counter: Counter = Counter()
    for c in comments:
        if c.get("sentiment") == sentiment_filter:
            counter.update(tokenize(c.get("comment", "")))
    if not counter:
        return []
    most_common = counter.most_common(top_n)
    max_count   = most_common[0][1]
    return [
        {"word": w, "count": cnt, "size": 12 + int((cnt / max_count) * 52)}
        for w, cnt in most_common
    ]


# ─── Spike Detection ──────────────────────────────────────────────────────────

def detect_spikes(
    scores: dict[str, float],
    threshold: float = 0.12,
    window: int = 3,
) -> list[dict]:
    """
    Detect dates where EMA score changed by >= threshold vs
    the rolling mean of the previous `window` days.
    """
    dates  = sorted(scores.keys())
    events = []
    for i in range(window, len(dates)):
        cur  = dates[i]
        prev = [scores[dates[j]] for j in range(i - window, i)]
        base = sum(prev) / len(prev)
        chg  = scores[cur] - base
        if abs(chg) >= threshold:
            events.append({
                "date":      cur,
                "direction": "spike" if chg > 0 else "drop",
                "magnitude": round(abs(chg), 4),
                "score":     round(scores[cur], 4),
                "baseline":  round(base, 4),
                "change":    round(chg, 4),
            })
    return events


# ─── Representative Comments for Spike Dates ──────────────────────────────────

def get_representative_comments_for_spikes(
    comments_by_day: dict[str, list[dict]],
    spike_events:    list[dict],
    window_days:     int = 1,
    max_per_spike:   int = 10,
) -> dict[str, list[str]]:
    """
    For each spike event, collect the most representative comments
    (cluster centroids if embeddings exist, otherwise sample by sentiment).

    Returns {date: [representative_comment_text, ...]}
    """
    from datetime import date as date_cls

    result: dict[str, list[str]] = {}

    for event in spike_events:
        event_date = event["date"]
        direction  = event["direction"]
        target_sentiment = 1 if direction == "spike" else 0

        # Gather comments from ±window_days around spike
        pool: list[dict] = []
        for d, clist in comments_by_day.items():
            try:
                delta = abs((date_cls.fromisoformat(d) - date_cls.fromisoformat(event_date)).days)
            except ValueError:
                continue
            if delta <= window_days:
                pool.extend(clist)

        if not pool:
            result[event_date] = []
            continue

        # Try cluster-based selection first
        has_embeddings = any(c.get("embedding") for c in pool)
        if has_embeddings:
            clusters = cluster_comments(
                pool,
                n_clusters=max_per_spike,
                sentiment_filter=target_sentiment,
            )
            result[event_date] = [c["representative_comment"] for c in clusters]
        else:
            # Fallback: pick comments with target sentiment, sort by length (proxy for detail)
            filtered = [c for c in pool if c.get("sentiment") == target_sentiment]
            filtered.sort(key=lambda x: len(x.get("comment", "")), reverse=True)
            result[event_date] = [c["comment"] for c in filtered[:max_per_spike]]

    return result


# ─── Groq LLM Summary ─────────────────────────────────────────────────────────

def _call_groq(prompt: str, max_tokens: int = 600) -> Optional[str]:
    if not GROQ_API_KEY:
        return None
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":       GROQ_MODEL,
        "max_tokens":  max_tokens,
        "temperature": 0.4,
        "messages":    [{"role": "user", "content": prompt}],
    }
    for attempt in range(3):
        try:
            resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=20)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except requests.exceptions.Timeout:
            logger.warning(f"Groq timeout attempt {attempt+1}")
            time.sleep(2 ** attempt)
        except Exception as e:
            logger.warning(f"Groq error attempt {attempt+1}: {e}")
            time.sleep(2 ** attempt)
    return None


def generate_explanation(
    brand:              str,
    spike_events:       list[dict],
    rep_comments:       dict[str, list[str]],
    start_date:         str,
    end_date:           str,
) -> str:
    """
    Build a tight prompt from cluster-representative comments and ask Groq.
    Total input is typically 15–25 comment lines — well within context limits.
    """
    if not spike_events:
        return (
            f"Sentiment for **{brand}** was stable during {start_date} → {end_date}. "
            "No significant spikes or drops were detected."
        )

    # Build compact context: only spike periods, only representative lines
    event_blocks = []
    for ev in spike_events[:5]:
        lines = rep_comments.get(ev["date"], [])
        direction_label = "Positive surge" if ev["direction"] == "spike" else "Negative drop"
        block = (
            f"{direction_label} on {ev['date']} "
            f"(score change: {ev['change']:+.3f}):\n"
            + "\n".join(f"  - {l[:180]}" for l in lines[:8])
        )
        event_blocks.append(block)

    prompt = f"""You are a brand analyst. Analyze YouTube comment sentiment for "{brand}".
Period: {start_date} to {end_date}

Detected sentiment events (each shown with its most representative comments):

{chr(10).join(event_blocks)}

Write a concise analysis (3–5 short paragraphs) that:
1. Explains what drove each positive spike
2. Explains what drove each negative drop
3. Identifies the key themes people care about
4. Gives 2 specific, actionable recommendations

Be direct. Use plain language. No bullet points."""

    result = _call_groq(prompt)
    if result:
        logger.info(f"Groq explanation generated for {brand} ({len(result)} chars)")
        return result

    # Rule-based fallback
    return _rule_based_explanation(brand, spike_events)


def _rule_based_explanation(brand: str, events: list[dict]) -> str:
    spikes = [e for e in events if e["direction"] == "spike"]
    drops  = [e for e in events if e["direction"] == "drop"]
    parts  = [f"Sentiment analysis for **{brand}**\n"]
    if spikes:
        dates = ", ".join(e["date"] for e in spikes[:3])
        parts.append(
            f"Positive sentiment surged on {dates}. This typically correlates with "
            "product launches, positive reviews, or trending content on YouTube."
        )
    if drops:
        dates = ", ".join(e["date"] for e in drops[:3])
        parts.append(
            f"Negative sentiment increased on {dates}. Common causes include "
            "critical reviews, product issues, or unfavorable comparisons."
        )
    parts.append(
        "Recommendation: Set up alerts for days where score changes exceed 0.12. "
        "Engage proactively on YouTube during sentiment drops."
    )
    return "\n\n".join(parts)


# ─── Master Analysis Function ─────────────────────────────────────────────────

def run_analysis(
    brand:            str,
    comments_all:     list[dict],
    comments_by_day:  dict[str, list[dict]],
    scores:           dict[str, float],
    spike_events:     list[dict],
    start_date:       str,
    end_date:         str,
) -> dict:
    """
    Full analysis for one brand over a date window.
    Returns structured payload for the frontend.
    """
    pos = sum(1 for c in comments_all if c.get("sentiment") == 1)
    neg = sum(1 for c in comments_all if c.get("sentiment") == 0)
    neu = sum(1 for c in comments_all if c.get("sentiment") == 2)
    total = len(comments_all)

    word_clouds = {
        "positive": build_word_frequencies(comments_all, 1),
        "negative": build_word_frequencies(comments_all, 0),
    }

    rep_comments = get_representative_comments_for_spikes(
        comments_by_day, spike_events
    )

    explanation = generate_explanation(
        brand, spike_events, rep_comments, start_date, end_date
    )

    return {
        "brand":  brand,
        "period": {"start": start_date, "end": end_date},
        "stats": {
            "total_comments": total,
            "positive":       pos,
            "negative":       neg,
            "neutral":        neu,
            "positive_pct":   round(pos / max(total, 1) * 100, 1),
            "negative_pct":   round(neg / max(total, 1) * 100, 1),
        },
        "word_clouds":   word_clouds,
        "spike_events":  spike_events,
        "explanation":   explanation,
    }
