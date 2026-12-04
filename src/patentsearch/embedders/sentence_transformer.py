"""
Embedding model wrapper.

Used twice in the demo (models set in config/demo.yaml):
- the search model, Qwen/Qwen3-Embedding-0.6B, which encodes the query
  (passage embeddings are precomputed and downloaded with the corpus);
- a small model, BAAI/bge-small-en-v1.5, that scores the sentences of a
  matched passage to highlight the evidence.

Both models are asymmetric: queries get an instruction prefix, passages
are embedded as they are. The prefix is applied here in one place.
"""

from __future__ import annotations

import numpy as np


class SentenceTransformerEmbedder:
    """Any sentence-transformers model, with an optional query prefix."""

    def __init__(self, model_name: str, query_instruction: str = "", max_seq_length: int | None = None):
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.max_seq_length = max_seq_length
        self._model = None  # lazily loaded sentence_transformers.SentenceTransformer

    @property
    def model(self):
        """Load the model once and reuse it for the process lifetime.

        On HuggingFace Spaces the weights are downloaded once and cached
        between restarts.
        """
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            # float32 on CPU: half precision is slow or unsupported there
            self._model = SentenceTransformer(self.model_name, device="cpu",
                                              model_kwargs={"torch_dtype": torch.float32})
            if self.max_seq_length:
                self._model.max_seq_length = self.max_seq_length
        return self._model

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Embed a list of passages (chunks) for indexing or comparison."""
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.astype("float32")

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single search query, with the query instruction prefix applied."""
        embedding = self.model.encode(
            self.query_instruction + query,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embedding.astype("float32")
