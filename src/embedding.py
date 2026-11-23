"""Sentence-transformer embedding helpers."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


DEFAULT_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def embed_texts(
    texts: Sequence[str],
    model_name: str = DEFAULT_MODEL_NAME,
) -> NDArray[np.float32]:
    """Encode text into sentence embeddings using Sentence Transformers."""
    if not texts:
        raise ValueError("At least one text is required to create embeddings.")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Texts must be non-empty strings.")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Sentence Transformers is required. Install project dependencies "
            "with `python -m pip install -r requirements.txt`."
        ) from exc

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        list(texts),
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 16,
    )
    return np.asarray(embeddings, dtype=np.float32)
