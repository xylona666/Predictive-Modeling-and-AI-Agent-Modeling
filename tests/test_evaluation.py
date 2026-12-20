import numpy as np
import pytest

from src.evaluation import ranking_metrics


def test_perfect_ranking_scores_one():
    labels = ["a", "a", "b", "b"]
    sims = np.array([
        [1.0, 0.9, 0.1, 0.0],
        [0.9, 1.0, 0.0, 0.1],
        [0.1, 0.0, 1.0, 0.8],
        [0.0, 0.1, 0.8, 1.0],
    ])
    assert ranking_metrics(sims, labels, k=1) == {"recall@1": 1.0, "map@1": 1.0}


def test_worst_ranking_scores_zero_at_k1():
    labels = ["a", "a", "b", "b"]
    sims = np.array([
        [1.0, 0.0, 0.9, 0.8],
        [0.0, 1.0, 0.8, 0.9],
        [0.9, 0.8, 1.0, 0.0],
        [0.8, 0.9, 0.0, 1.0],
    ])
    assert ranking_metrics(sims, labels, k=1) == {"recall@1": 0.0, "map@1": 0.0}


def test_requires_a_repeated_label():
    with pytest.raises(ValueError):
        ranking_metrics(np.eye(2), ["a", "b"])
