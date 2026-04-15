"""
Filtering utilities for comments.
Handles language detection, spam filtering, and deduplication.
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Minimum comment length to be considered meaningful
MIN_COMMENT_LENGTH = 10
MAX_COMMENT_LENGTH = 2000

# Common spam patterns
SPAM_PATTERNS = [
    re.compile(r"(sub.*back|follow.*back)", re.IGNORECASE),
    re.compile(r"(check.*my.*channel|visit.*my.*channel)", re.IGNORECASE),
    re.compile(r"(https?://\S+){2,}"),  # Multiple URLs
    re.compile(r"(.)\1{10,}"),          # Repeated characters
]

# ASCII threshold for English detection (rough heuristic)
ASCII_RATIO_THRESHOLD = 0.85


def is_english(text: str) -> bool:
    """
    Lightweight English detection using ASCII character ratio.
    Returns True if text is likely English.
    Falls back to langdetect if available.
    """
    if not text:
        return False

    try:
        from langdetect import detect, LangDetectException
        try:
            return detect(text) == "en"
        except LangDetectException:
            return False
    except ImportError:
        pass

    # Fallback: ASCII ratio heuristic
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    ratio = ascii_chars / max(len(text), 1)
    return ratio >= ASCII_RATIO_THRESHOLD


def is_spam(text: str) -> bool:
    """Detect obvious spam comments."""
    for pattern in SPAM_PATTERNS:
        if pattern.search(text):
            return True
    return False


def clean_text(text: str) -> str:
    """
    Normalize comment text:
    - Strip leading/trailing whitespace
    - Collapse multiple spaces/newlines
    - Remove zero-width characters
    """
    # Remove zero-width and control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\ufeff]", "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_valid_comment(text: str) -> bool:
    """
    Full validation pipeline for a comment.
    Returns True if the comment should be kept.
    """
    if not text:
        return False

    cleaned = clean_text(text)

    if len(cleaned) < MIN_COMMENT_LENGTH:
        return False

    if len(cleaned) > MAX_COMMENT_LENGTH:
        return False

    if not is_english(cleaned):
        return False

    if is_spam(cleaned):
        return False

    return True


def filter_comments(comments: list[dict]) -> list[dict]:
    """
    Filter a list of comment dicts.
    Each dict must have a 'text' key.
    Returns filtered and deduplicated list.
    """
    seen_texts: set[str] = set()
    filtered: list[dict] = []

    for comment in comments:
        text = clean_text(comment.get("text", ""))
        if not text:
            continue

        # Deduplicate by normalized lowercase text
        normalized = text.lower().strip()
        if normalized in seen_texts:
            continue

        if not is_valid_comment(text):
            continue

        seen_texts.add(normalized)
        comment["text"] = text  # Update with cleaned version
        filtered.append(comment)

    removed = len(comments) - len(filtered)
    if removed > 0:
        logger.debug(f"Filtered out {removed}/{len(comments)} comments")

    return filtered
