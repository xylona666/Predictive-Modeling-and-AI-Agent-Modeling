import numpy as np
import pytest

from src.similarity import cosine_similarity_matrix


def test_identical_vectors_have_similarity_one():
    sims = cosine_similarity_matrix([[1.0, 2.0], [2.0, 4.0]])
    assert sims[0, 1] == pytest.approx(1.0)


def test_orthogonal_vectors_have_similarity_zero():
    sims = cosine_similarity_matrix([[1.0, 0.0], [0.0, 3.0]])
    assert sims[0, 1] == pytest.approx(0.0)


def test_matrix_is_symmetric_with_unit_diagonal():
    rng = np.random.default_rng(0)
    sims = cosine_similarity_matrix(rng.normal(size=(5, 8)))
    assert np.allclose(sims, sims.T)
    assert np.allclose(np.diag(sims), 1.0)


@pytest.mark.parametrize("bad", [[1.0, 2.0], [[0.0, 0.0]], [[np.nan, 1.0]]])
def test_rejects_invalid_input(bad):
    with pytest.raises(ValueError):
        cosine_similarity_matrix(bad)
