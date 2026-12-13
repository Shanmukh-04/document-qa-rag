"""Sentence Transformers embedding model."""

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.config import EMBEDDING_MODEL


class Embedder:
    """Turns text into unit-length vectors.

    Loading the model is slow, so create one instance and share it.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str | None = None):
        # device=None lets the library use a GPU when there is one.
        self._model = SentenceTransformer(model_name, device=device)
        self.dimension: int = self._model.get_embedding_dimension()
        # Two positions are taken by the special start and end tokens.
        self.max_tokens: int = self._model.max_seq_length - 2

    def count_tokens(self, text: str) -> int:
        """Number of model tokens in ``text``, without special tokens."""
        tokens = self._model.tokenizer.encode(text, add_special_tokens=False, verbose=False)
        return len(tokens)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a float32 array of shape ``(len(texts), dimension)``."""
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")
