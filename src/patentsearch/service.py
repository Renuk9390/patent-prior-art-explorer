"""
SearchService: the single entry point the user interface calls.

Search = semantic search (Qwen3-Embedding-0.6B over claim and abstract
passages, best passage per patent) fused with keyword search (BM25 over
whole patents) by reciprocal rank fusion. This combination is what the
G06N Prior-Art Benchmark recommends for a CPU-only deployment.

The UI never talks to the models, the indexes or the LLM directly, so
any of them can be replaced through the settings file or this wiring.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from patentsearch.config import AppConfig, load_config
from patentsearch.core.types import PatentHit
from patentsearch.corpus import PatentCorpus, load_corpus
from patentsearch.embedders.base import Embedder
from patentsearch.eval.qrels import same_applicant
from patentsearch.explain.highlight import explain_match
from patentsearch.llm import make_llm_provider
from patentsearch.llm.base import LLMProvider
from patentsearch.retrievers.dense import DenseRetriever
from patentsearch.retrievers.fusion import rrf


@dataclass
class SearchOutput:
    hits: list[PatentHit]                 # the top results, best first
    ranking: list[str]                    # all fused candidates (publication numbers), best first


@dataclass
class CitedPatent:
    doc_id: str
    title: str
    assignees: str
    url: str | None
    source: str                           # examiner / applicant / both
    same_applicant: bool
    rank: int | None                      # rank in the demo's ranking, None if not in it


class SearchService:
    def __init__(self, config: AppConfig, corpus: PatentCorpus, embedder: Embedder,
                 keyword=None, highlighter: Embedder | None = None, llm: LLMProvider | None = None):
        self.config = config
        self.corpus = corpus
        self.dense = DenseRetriever(embedder, corpus)
        self.keyword = keyword
        self.highlighter = highlighter
        self.llm = llm

    # ── Construction ────────────────────────────────────────────────
    @classmethod
    def from_config(cls, config: AppConfig | None = None) -> "SearchService":
        config = config or load_config()
        r = config.retriever
        if r.cpu_threads:
            import torch

            torch.set_num_threads(r.cpu_threads)

        from patentsearch.embedders.sentence_transformer import SentenceTransformerEmbedder

        corpus = load_corpus(config.corpus)
        embedder = SentenceTransformerEmbedder(r.dense_model, r.query_instruction, r.max_seq_length)
        keyword = None
        if r.bm25:
            from patentsearch.retrievers.bm25 import BM25Retriever

            keyword = BM25Retriever(corpus)
        highlighter = SentenceTransformerEmbedder(config.explain.model_name, config.explain.query_instruction)
        return cls(config, corpus, embedder, keyword, highlighter, make_llm_provider(config.llm))

    # ── Search ──────────────────────────────────────────────────────
    def search(self, query: str, top_k: int | None = None) -> SearchOutput:
        top_k = top_k or self.config.search.top_k
        n = self.config.retriever.candidates
        scores = self.dense.passage_scores(query)
        dense_top, _ = self.dense.rank(scores, n)
        rankings = [dense_top]
        keyword_top: list[int] = []
        if self.keyword is not None:
            keyword_top = self.keyword.rank(query, n)
            rankings.append(keyword_top)
        fused = rrf(rankings, k=self.config.retriever.fusion_k)

        dense_pos = {d: i + 1 for i, d in enumerate(dense_top)}
        keyword_pos = {d: i + 1 for i, d in enumerate(keyword_top)}
        hits = []
        for rank, (doc_index, score) in enumerate(fused[:top_k], start=1):
            hits.append(self._hit(rank, doc_index, score, scores, dense_pos, keyword_pos))
        # Fused list cut to the same depth as each ranker (as in the benchmark)
        ranking = [str(self.corpus.doc_ids[d]) for d, _ in fused[:n]]
        return SearchOutput(hits=hits, ranking=ranking)

    def _hit(self, rank, doc_index, score, scores, dense_pos, keyword_pos) -> PatentHit:
        c = self.corpus
        doc_id = str(c.doc_ids[doc_index])
        p = c.patents.loc[doc_id]
        row = self.dense.best_passage(scores, doc_index)
        return PatentHit(
            rank=rank, doc_id=doc_id, title=str(p.get("title") or ""),
            assignees=str(p.get("assignees") or ""), url=p.get("url"),
            filing_date=_int_or_none(p.get("filing_date")), cpc=str(p.get("first_cpc") or ""),
            score=float(score), passage_section=str(c.passage_section[row]),
            passage_label=str(c.passage_label[row]), passage_text=str(c.passage_text[row]),
            dense_rank=dense_pos.get(doc_index), keyword_rank=keyword_pos.get(doc_index),
        )

    def is_same_applicant(self, applicant: str | None, hit: PatentHit) -> bool:
        """True if `applicant` (free text, several names separated by ';')
        matches an applicant of the hit after name normalisation."""
        return bool(applicant and applicant.strip()) and same_applicant(applicant, hit.assignees)

    def warm_up(self) -> None:
        """Load both models now (they load lazily), so the first visitor
        does not wait for them."""
        self.search("warm up query: a method of training a neural network", top_k=1)
        self.explain("neural network", "A neural network is trained. It is used for inference.")

    # ── Real cases from the benchmark ───────────────────────────────
    def real_cases(self) -> list[dict]:
        """The benchmark queries listed in the settings, for the 'Try a real case' view."""
        q = self.corpus.queries
        if q is None or self.corpus.qrels is None:
            return []
        cases = []
        for qid in self.config.real_cases:
            if qid not in q.index:
                continue
            r = q.loc[qid]
            year = str(r["priority_date"])[:4]
            cases.append({"id": qid, "title": str(r["title"]), "assignees": str(r["assignees"]),
                          "year": year, "query": str(r["query"]), "url": r.get("url")})
        return cases

    def cited_patents(self, query_id: str, ranking: list[str]) -> list[CitedPatent]:
        """Corpus patents cited by a benchmark query, with who cited them and
        where they appear in `ranking`."""
        qrels = self.corpus.qrels
        pos = {d: i + 1 for i, d in enumerate(ranking)}
        out = []
        for r in qrels[qrels["query_id"] == query_id].itertuples():
            p = self.corpus.patents.loc[r.doc_id]
            out.append(CitedPatent(doc_id=r.doc_id, title=str(p["title"]), assignees=str(p["assignees"]),
                                   url=p.get("url"), source=r.source, same_applicant=bool(r.same_applicant),
                                   rank=pos.get(r.doc_id)))
        out.sort(key=lambda c: (c.rank is None, c.rank or 0))
        return out

    # ── Explanation ─────────────────────────────────────────────────
    def explain(self, query: str, passage: str) -> dict:
        """Local sentence-level evidence: which parts of the passage match best."""
        if self.highlighter is None:
            return {"sentences": [], "highlighted": []}
        return explain_match(query, passage, self.highlighter, top_n=self.config.search.highlight_sentences)

    @property
    def llm_configured(self) -> bool:
        return self.llm is not None and self.llm.is_configured

    def analyse(self, query: str, passage: str) -> str | None:
        """Optional LLM prior-art analysis; None if unavailable."""
        if self.llm is None:
            return None
        return self.llm.analyse(query, passage)


def _int_or_none(value):
    try:
        return None if value is None or (isinstance(value, float) and np.isnan(value)) else int(value)
    except (TypeError, ValueError):
        return None
