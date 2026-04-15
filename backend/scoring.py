"""
Sentiment scoring pipeline.

Daily score:
  score_today = (positive - negative) / (positive + negative)
  Returns value in [-1, +1]; 0.0 if no pos/neg comments.

EMA smoothing:
  score_final = 0.2 * score_today + 0.8 * prev_score
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

EMA_ALPHA = 0.2          # Weight for today's score
EMA_SEED = 0.0           # Starting EMA when no history exists


def compute_daily_score(positive: int, negative: int) -> Optional[float]:
    """
    Compute raw daily sentiment score.
    Returns None if there's no data (pos + neg == 0).
    """
    total = positive + negative
    if total == 0:
        return None
    return (positive - negative) / total


def apply_ema(score_today: float, prev_score: float, alpha: float = EMA_ALPHA) -> float:
    """Apply exponential moving average smoothing."""
    return alpha * score_today + (1 - alpha) * prev_score


def compute_scores_for_brand(
    sentiment_counts: dict[str, dict],
    date_range: list[str],
) -> dict[str, float]:
    """
    Compute EMA-smoothed sentiment scores for a brand across a date range.

    Args:
        sentiment_counts: {date: {positive: N, negative: N, neutral: N}}
        date_range: sorted list of date strings (YYYY-MM-DD)

    Returns:
        {date: ema_score}
    """
    scores: dict[str, float] = {}
    prev_ema = EMA_SEED

    for date in date_range:
        counts = sentiment_counts.get(date, {})
        positive = counts.get("positive", 0)
        negative = counts.get("negative", 0)

        daily_score = compute_daily_score(positive, negative)

        if daily_score is None:
            # No new data → carry forward EMA unchanged
            ema = prev_ema
        else:
            ema = apply_ema(daily_score, prev_ema)
            prev_ema = ema

        scores[date] = round(ema, 6)
        logger.debug(
            f"{date}: pos={positive}, neg={negative}, "
            f"daily={daily_score}, ema={ema:.4f}"
        )

    return scores


def detect_spikes(
    scores: dict[str, float],
    threshold: float = 0.15,
    window: int = 3,
) -> list[dict]:
    """
    Detect significant sentiment spikes and drops.

    A spike/drop is detected when the score changes by more than
    `threshold` compared to the rolling mean of the previous `window` days.

    Returns list of {date, direction, magnitude, score} dicts.
    """
    dates = sorted(scores.keys())
    events = []

    for i in range(window, len(dates)):
        current_date = dates[i]
        current_score = scores[current_date]

        # Rolling baseline from previous window days
        window_scores = [scores[dates[j]] for j in range(i - window, i)]
        baseline = sum(window_scores) / len(window_scores)

        change = current_score - baseline

        if abs(change) >= threshold:
            events.append(
                {
                    "date": current_date,
                    "direction": "spike" if change > 0 else "drop",
                    "magnitude": round(abs(change), 4),
                    "score": current_score,
                    "baseline": round(baseline, 4),
                    "change": round(change, 4),
                }
            )

    return events
