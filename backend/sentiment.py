"""
Sentiment analysis client.
Calls the external sentiment API with batching, retry, and fallback logic.

API: POST http://51.21.162.129:5000/
Input:  {"comments": ["text1", "text2", ...]}
Output: {"predictions": [1, 0, 2, ...]}

Labels:
  0 = negative
  1 = positive
  2 = neutral (ignored in scoring)
"""

import logging
import time
from typing import Optional
import requests

logger = logging.getLogger(__name__)

SENTIMENT_API_URL = "http://51.21.162.129:5000/predict"
BATCH_SIZE = 100          # Comments per API call
MAX_RETRIES = 3
RETRY_DELAY = 2.0        # seconds (exponential backoff base)
REQUEST_TIMEOUT = 30     # seconds


class SentimentClient:
    def __init__(
        self,
        api_url: str = SENTIMENT_API_URL,
        batch_size: int = BATCH_SIZE,
        max_retries: int = MAX_RETRIES,
        timeout: int = REQUEST_TIMEOUT,
    ):
        self.api_url = api_url
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})

    def _call_api(self, comments: list[str]) -> Optional[list[int]]:
        """
        Call sentiment API for a batch of comments.
        Returns list of predictions or None on failure.
        """
        payload = {"comments": comments}

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._session.post(
                    self.api_url,
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                data = response.json()

                predictions = data.get("predictions", [])
                if len(predictions) != len(comments):
                    logger.warning(
                        f"Prediction count mismatch: "
                        f"expected {len(comments)}, got {len(predictions)}"
                    )
                    # Pad or truncate to match
                    predictions = (predictions + [2] * len(comments))[: len(comments)]

                return predictions

            except requests.exceptions.Timeout:
                logger.warning(
                    f"Sentiment API timeout (attempt {attempt}/{self.max_retries})"
                )
            except requests.exceptions.ConnectionError:
                logger.warning(
                    f"Sentiment API connection error "
                    f"(attempt {attempt}/{self.max_retries})"
                )
            except requests.exceptions.HTTPError as e:
                logger.warning(
                    f"Sentiment API HTTP error {e.response.status_code} "
                    f"(attempt {attempt}/{self.max_retries})"
                )
            except (ValueError, KeyError) as e:
                logger.error(f"Sentiment API response parse error: {e}")
                return None  # Don't retry parse errors

            if attempt < self.max_retries:
                delay = RETRY_DELAY * (2 ** (attempt - 1))  # Exponential backoff
                logger.info(f"Retrying in {delay:.1f}s...")
                time.sleep(delay)

        logger.error(
            f"Sentiment API failed after {self.max_retries} attempts. "
            "Skipping this batch."
        )
        return None

    def analyze_batch(self, comments: list[str]) -> list[Optional[int]]:
        """
        Analyze a list of comments in batches.
        Returns list of predictions (None where batch failed).
        """
        results: list[Optional[int]] = []

        for i in range(0, len(comments), self.batch_size):
            batch = comments[i : i + self.batch_size]
            predictions = self._call_api(batch)

            if predictions is None:
                # Fallback: mark entire batch as None (will be skipped in scoring)
                results.extend([None] * len(batch))
                logger.warning(
                    f"Batch {i // self.batch_size + 1} failed — "
                    f"{len(batch)} comments skipped"
                )
            else:
                results.extend(predictions)

            # Small delay between batches to avoid hammering the API
            if i + self.batch_size < len(comments):
                time.sleep(0.2)

        return results

    def analyze_comments(
        self, comment_docs: list[dict]
    ) -> list[tuple]:
        """
        Analyze comment documents from MongoDB.
        Each doc has '_id' and 'comment' fields.
        Returns list of (_id, sentiment) tuples.
        """
        if not comment_docs:
            return []

        texts = [doc["comment"] for doc in comment_docs]
        predictions = self.analyze_batch(texts)

        updates = []
        for doc, pred in zip(comment_docs, predictions):
            if pred is not None:
                updates.append((doc["_id"], pred))

        logger.info(
            f"Analyzed {len(updates)}/{len(comment_docs)} comments successfully"
        )
        return updates

    def close(self):
        self._session.close()
