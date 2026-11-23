"""Ranking metrics for similarity results with optional topic labels."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike


def ranking_metrics(
    similarities: ArrayLike,
    labels: Sequence[str],
    k: int = 5,
) -> dict[str, float]:
    """Calculate macro Recall@k and MAP@k, excluding each row's self-match."""
    matrix = np.asarray(similarities, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Similarities must be a square matrix.")
    if matrix.shape[0] != len(labels):
        raise ValueError("The number of labels must match the similarity matrix.")
    if not labels:
        raise ValueError("At least one label is required.")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")
    if not np.isfinite(matrix).all():
        raise ValueError("Similarities must contain only finite values.")

    recall_scores: list[float] = []
    average_precision_scores: list[float] = []

    for row_index, label in enumerate(labels):
        candidates = np.arange(len(labels)) != row_index
        relevant = np.asarray(labels, dtype=object)[candidates] == label
        relevant_count = int(relevant.sum())
        if relevant_count == 0:
            continue

        candidate_indices = np.flatnonzero(candidates)
        ranked_indices = candidate_indices[
            np.argsort(matrix[row_index, candidates])[::-1]
        ][:k]
        ranked_relevance = np.asarray(labels, dtype=object)[ranked_indices] == label
        hits = int(ranked_relevance.sum())
        recall_scores.append(hits / relevant_count)

        precisions = [
            sum(ranked_relevance[:position]) / position
            for position in range(1, len(ranked_relevance) + 1)
            if ranked_relevance[position - 1]
        ]
        average_precision_scores.append(
            sum(precisions) / min(relevant_count, k) if precisions else 0.0
        )

    if not recall_scores:
        raise ValueError("At least one label must occur more than once for evaluation.")
    return {
        f"recall@{k}": float(np.mean(recall_scores)),
        f"map@{k}": float(np.mean(average_precision_scores)),
    }
