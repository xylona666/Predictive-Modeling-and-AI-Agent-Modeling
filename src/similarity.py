"""Similarity calculations for conversation embeddings."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def cosine_similarity_matrix(embeddings: ArrayLike) -> NDArray[np.float64]:
    """Return pairwise cosine similarities for a 2D embedding matrix."""
    vectors = np.asarray(embeddings, dtype=np.float64)
    if vectors.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional array.")
    if vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise ValueError("Embeddings must contain at least one non-empty vector.")
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings must contain only finite values.")

    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise ValueError("Cosine similarity is undefined for zero-length embeddings.")
    normalized = vectors / norms[:, np.newaxis]
    similarities = normalized @ normalized.T
    return np.clip(similarities, -1.0, 1.0)
