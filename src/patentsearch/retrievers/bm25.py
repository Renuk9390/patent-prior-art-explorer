"""Keyword search: BM25 over whole patents (abstract and all claims)."""

from __future__ import annotations

from patentsearch.corpus import PatentCorpus


class BM25Retriever:
    def __init__(self, corpus: PatentCorpus):
        import bm25s
        import Stemmer

        self._bm25s = bm25s
        self._stemmer = Stemmer.Stemmer("english")
        self.retriever = bm25s.BM25()
        tokens = bm25s.tokenize(corpus.document_texts(), stopwords="en",
                                stemmer=self._stemmer, show_progress=False)
        self.retriever.index(tokens, show_progress=False)
        self.n_docs = corpus.n_patents

    def rank(self, query: str, n: int) -> list[int]:
        """Top-n patents as indices into corpus.doc_ids (patents with no
        matching word are left out)."""
        tokens = self._bm25s.tokenize([query], stopwords="en", stemmer=self._stemmer, show_progress=False)
        docs, scores = self.retriever.retrieve(tokens, k=min(n, self.n_docs), show_progress=False)
        return [int(d) for d, s in zip(docs[0], scores[0]) if s > 0]
