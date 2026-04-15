"""
Embedding pipeline for comment vectorization.

Strategy:
  1. Try local sentence-transformers (all-MiniLM-L6-v2, 80MB, fast, free)
  2. Fall back to Groq embedding API if local model unavailable

Embeddings are stored once per comment in MongoDB.
Never re-embed an already-embedded comment.

Embedding is used for:
  - Semantic clustering (themes extraction)
  - Representative comment selection (feed cluster centroids to LLM)
  - Better word-cloud replacement in future
"""

import os
import logging
import time
from typing import Optional

import numpy as np
import requests

logger = logging.getLogger(__name__)

GROQ_API_KEY        = os.getenv("GROQ_API_KEY", "")
GROQ_EMBED_MODEL    = "nomic-embed-text-v1.5"   # available on Groq
EMBED_BATCH_SIZE    = 64
LOCAL_MODEL_NAME    = "all-MiniLM-L6-v2"


class EmbeddingClient:
    """
    Produces 384-dim (local) or 768-dim (Groq) embeddings.
    Auto-detects which backend to use.
    """

    def __init__(self):
        self._local_model  = None
        self._use_local    = None   # resolved lazily
        self._groq_session = None

    def _try_load_local(self) -> bool:
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading local embedding model: {LOCAL_MODEL_NAME}")
            self._local_model = SentenceTransformer(LOCAL_MODEL_NAME)
            logger.info("Local embedding model ready")
            return True
        except ImportError:
            logger.info("sentence-transformers not installed — will use Groq embeddings")
            return False
        except Exception as e:
            logger.warning(f"Failed to load local model: {e} — falling back to Groq")
            return False

    def _resolve_backend(self):
        if self._use_local is not None:
            return
        self._use_local = self._try_load_local()
        if not self._use_local:
            logger.info("No embedding backend available — embeddings disabled")
            self._use_local = False  # mark as resolved, won't retry

    def embed(self, texts: list[str]) -> list[Optional[list[float]]]:
        self._resolve_backend()
        if self._use_local and self._local_model:
            return self._embed_local(texts)
        # No backend available — return None for all
        logger.debug("Embeddings skipped — no backend available")
        return [None] * len(texts)

    # ─── Local ────────────────────────────────────────────────────────────────

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        vecs = self._local_model.encode(
            texts,
            batch_size=EMBED_BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return vecs.tolist()

    # ─── Groq ─────────────────────────────────────────────────────────────────

    def _embed_groq_batch(self, texts: list[str]) -> Optional[list[list[float]]]:
        if self._groq_session is None:
            self._groq_session = requests.Session()
            self._groq_session.headers.update({
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type":  "application/json",
            })
        try:
            resp = self._groq_session.post(
                "https://api.groq.com/openai/v1/embeddings",
                json={"model": GROQ_EMBED_MODEL, "input": texts},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            return [item["embedding"] for item in data["data"]]
        except Exception as e:
            logger.error(f"Groq embedding error: {e}")
            return None

    def _embed_groq(self, texts: list[str]) -> list[Optional[list[float]]]:
        results: list[Optional[list[float]]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i: i + EMBED_BATCH_SIZE]
            vecs  = self._embed_groq_batch(batch)
            if vecs:
                results.extend(vecs)
            else:
                results.extend([None] * len(batch))
            if i + EMBED_BATCH_SIZE < len(texts):
                time.sleep(0.2)
        return results

    # ─── Public API ───────────────────────────────────────────────────────────

    def embed(self, texts: list[str]) -> list[Optional[list[float]]]:
        """
        Embed a list of texts.
        Returns list of float vectors (or None where embedding failed).
        """
        self._resolve_backend()
        if self._use_local:
            return self._embed_local(texts)
        return self._embed_groq(texts)

    def embed_comments(self, comment_docs: list[dict]) -> list[tuple]:
        """
        Embed comment documents from MongoDB.
        Each doc: {"_id": ..., "comment": ...}
        Returns list of (_id, embedding) tuples.
        Skips docs where embedding failed.
        """
        if not comment_docs:
            return []
        texts = [d["comment"] for d in comment_docs]
        vecs  = self.embed(texts)
        return [
            (doc["_id"], vec)
            for doc, vec in zip(comment_docs, vecs)
            if vec is not None
        ]

    def close(self):
        if self._groq_session:
            self._groq_session.close()


# ─── Clustering ───────────────────────────────────────────────────────────────

def cluster_comments(
    comments: list[dict],
    n_clusters: int = 5,
    sentiment_filter: Optional[int] = None,
) -> list[dict]:
    """
    Cluster embedded comments into n_clusters thematic groups.
    Returns one representative comment per cluster (closest to centroid).

    comments: list of dicts with 'comment', 'embedding', 'sentiment' keys
    sentiment_filter: 1=positive, 0=negative, None=all

    Returns list of {cluster_id, representative_comment, cluster_size, sentiment}
    """
    if sentiment_filter is not None:
        comments = [c for c in comments if c.get("sentiment") == sentiment_filter]

    # Filter to only those with embeddings
    embedded = [c for c in comments if c.get("embedding")]
    if len(embedded) < n_clusters:
        # Not enough data to cluster — return as-is
        return [
            {"cluster_id": i, "representative_comment": c["comment"],
             "cluster_size": 1, "sentiment": c.get("sentiment")}
            for i, c in enumerate(embedded)
        ]

    try:
        from sklearn.cluster import KMeans
    except ImportError:
        logger.warning("scikit-learn not installed — skipping clustering, using random sample")
        import random
        sample = random.sample(embedded, min(n_clusters, len(embedded)))
        return [
            {"cluster_id": i, "representative_comment": c["comment"],
             "cluster_size": 1, "sentiment": c.get("sentiment")}
            for i, c in enumerate(sample)
        ]

    matrix = np.array([c["embedding"] for c in embedded])
    k      = min(n_clusters, len(embedded))

    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    labels = km.fit_predict(matrix)

    clusters = []
    for cid in range(k):
        indices = [i for i, l in enumerate(labels) if l == cid]
        if not indices:
            continue

        # Find comment closest to cluster centroid
        centroid = km.cluster_centers_[cid]
        vecs     = matrix[indices]
        dists    = np.linalg.norm(vecs - centroid, axis=1)
        best_idx = indices[np.argmin(dists)]

        clusters.append({
            "cluster_id":              cid,
            "representative_comment":  embedded[best_idx]["comment"],
            "cluster_size":            len(indices),
            "sentiment":               embedded[best_idx].get("sentiment"),
        })

    clusters.sort(key=lambda x: x["cluster_size"], reverse=True)
    logger.info(
        f"Clustered {len(embedded)} comments → {len(clusters)} themes "
        f"(sentiment_filter={sentiment_filter})"
    )
    return clusters
