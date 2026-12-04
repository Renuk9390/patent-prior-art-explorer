"""
Dense retrieval over passages, ranked per patent by the best passage (MaxP).

Exact search: one matrix product over all passage embeddings. For the
demo corpus (about 180,000 passages) this takes well under a second on a
CPU; a much larger corpus would swap this for an approximate index
without changing the interface.
"""

from __future__ import annotations

import numpy as np

from patentsearch.corpus import PatentCorpus
from patentsearch.embedders.base import Embedder


class DenseRetriever:
    def __init__(self, embedder: Embedder, corpus: PatentCorpus):
        self.embedder = embedder
        self.corpus = corpus

    def passage_scores(self, query: str) -> np.ndarray:
        """Cosine similarity of the query to every passage."""
        q = self.embedder.embed_query(query).astype(np.float32)
        return self.corpus.embeddings @ q

    def rank(self, scores: np.ndarray, n: int) -> tuple[list[int], np.ndarray]:
        """Top-n patents (as indices into corpus.doc_ids) by best passage score,
        and the best-passage score of every patent."""
        doc_scores = np.maximum.reduceat(scores, self.corpus.starts)
        n = min(n, len(doc_scores))
        top = np.argpartition(-doc_scores, n - 1)[:n]
        top = top[np.argsort(-doc_scores[top], kind="stable")]
        return top.tolist(), doc_scores

    def best_passage(self, scores: np.ndarray, doc_index: int) -> int:
        """Row of the best-scoring passage of one patent."""
        rows = self.corpus.passages_of(doc_index)
        return rows.start + int(np.argmax(scores[rows.start:rows.stop]))
