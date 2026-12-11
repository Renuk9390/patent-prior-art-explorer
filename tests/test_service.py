"""
Tests for the corpus loader, retrievers and search service. They use a
tiny corpus and a fake word-hashing embedder, so no model is downloaded:
    python -m pytest tests
"""

import hashlib
import re

import numpy as np
import pandas as pd
import pytest

from patentsearch.config import AppConfig, load_config
from patentsearch.corpus import from_frames, load_corpus
from patentsearch.retrievers.bm25 import BM25Retriever
from patentsearch.retrievers.fusion import rrf
from patentsearch.service import SearchService


class FakeEmbedder:
    dim = 256

    def _vec(self, text):
        v = np.zeros(self.dim, dtype="float32")
        for w in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return v / (np.linalg.norm(v) + 1e-9)

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, query):
        return self._vec(query)


class FakeLLM:
    is_configured = True

    def analyse(self, query, passage):
        return f"analysis of {query}"


PATENTS = pd.DataFrame({
    "publication_number": ["US-1-B2", "US-2-B2", "US-3-B2"],
    "family_id": ["f1", "f2", "f3"],
    "title": ["Battery cooling", "Image classifier", "Speech model"],
    "assignees": ["ACME CORP", "Globex Inc", "ACME Corporation"],
    "filing_date": [20150101, 20160101, 20170101],
    "first_cpc": ["G06N3/02", "G06N3/08", "G06N20/00"],
    "url": ["u1", "u2", "u3"],
})
# Passages deliberately not grouped by patent: the loader must group them.
PASSAGES = pd.DataFrame({
    "publication_number": ["US-2-B2", "US-1-B2", "US-3-B2", "US-1-B2", "US-2-B2"],
    "section": ["abstract", "abstract", "abstract", "independent_claim", "independent_claim"],
    "label": ["Abstract", "Abstract", "Abstract", "Claim 1", "Claim 1"],
    "text": [
        "A neural network classifies images of animals.",
        "A battery pack with a cooling plate.",
        "A speech recognition model transcribes audio.",
        "A method of cooling a battery using liquid coolant flowing through a plate.",
        "A method of training a convolutional network on labelled images.",
    ],
})
QUERIES = pd.DataFrame({
    "publication_number": ["US-2023-A1"], "family_id": ["q1"], "kind_code": ["A1"],
    "priority_date": [20220301], "title": ["Cooling batteries"], "assignees": ["ACME CORP"],
    "query": ["cooling a battery with liquid coolant"], "url": ["uq"],
})
QRELS = pd.DataFrame({
    "query_id": ["US-2023-A1", "US-2023-A1"], "doc_id": ["US-1-B2", "US-2-B2"],
    "source": ["examiner", "applicant"], "same_applicant": [True, False],
})


def make_corpus():
    emb = FakeEmbedder().embed_passages(PASSAGES["text"].tolist())
    return from_frames(PATENTS, PASSAGES, emb, QUERIES, QRELS)


def make_service(bm25=True, llm=None):
    cfg = AppConfig()
    cfg.search.top_k = 3
    cfg.real_cases = ["US-2023-A1", "US-unknown"]
    corpus = make_corpus()
    keyword = BM25Retriever(corpus) if bm25 else None
    return SearchService(cfg, corpus, FakeEmbedder(), keyword, FakeEmbedder(), llm)


def test_corpus_groups_passages_and_keeps_embeddings_aligned():
    c = make_corpus()
    assert list(c.doc_ids) == ["US-1-B2", "US-2-B2", "US-3-B2"]
    assert list(c.starts) == [0, 2, 4]
    for row in range(c.n_passages):
        # each embedding row still belongs to its passage text
        assert np.allclose(c.embeddings[row], FakeEmbedder().embed_query(c.passage_text[row]))
        assert c.doc_ids[c.passage_doc[row]] in PASSAGES.loc[PASSAGES.text == c.passage_text[row], "publication_number"].values
    assert c.passages_of(2) == range(4, 5)
    assert "cooling plate" in c.document_texts()[0]


def test_corpus_rejects_mismatched_embeddings():
    with pytest.raises(ValueError):
        from_frames(PATENTS, PASSAGES, np.zeros((2, 4), dtype="float32"))


def test_load_corpus_from_local_folder(tmp_path):
    (tmp_path / "embeddings").mkdir()
    PATENTS.to_parquet(tmp_path / "patents.parquet")
    PASSAGES.to_parquet(tmp_path / "passages.parquet")
    QUERIES.to_parquet(tmp_path / "queries.parquet")
    QRELS.to_parquet(tmp_path / "qrels.parquet")
    np.save(tmp_path / "embeddings" / "e.npy", FakeEmbedder().embed_passages(PASSAGES["text"].tolist()).astype("float16"))
    cfg = AppConfig().corpus
    cfg.source, cfg.local_dir, cfg.embeddings_file = "local", str(tmp_path), "embeddings/e.npy"
    c = load_corpus(cfg)
    assert c.n_patents == 3 and c.embeddings.dtype == np.float32 and c.queries is not None


def test_hub_source_needs_a_dataset_name(monkeypatch):
    monkeypatch.delenv("PATENTSEARCH_DATASET", raising=False)
    monkeypatch.delenv("PATENTSEARCH_DATA_DIR", raising=False)
    with pytest.raises(ValueError, match="repo_id"):
        load_corpus(AppConfig().corpus)


def test_rrf_sums_reciprocal_ranks():
    fused = rrf([[1, 2, 3], [3, 1]], k=60)
    scores = dict(fused)
    assert fused[0][0] == 1
    assert scores[3] == pytest.approx(1 / 63 + 1 / 61)


def test_search_finds_the_right_patent_and_best_passage():
    out = make_service().search("battery cooled by liquid coolant flowing through a plate")
    top = out.hits[0]
    assert top.doc_id == "US-1-B2" and top.rank == 1
    assert top.passage_label == "Claim 1" and top.passage_section == "independent_claim"
    assert top.dense_rank == 1 and top.keyword_rank == 1
    assert top.title == "Battery cooling" and top.filing_date == 20150101
    assert out.ranking[0] == "US-1-B2" and len(out.hits) <= 3
    assert len(out.ranking) <= make_service().config.retriever.candidates


def test_search_without_bm25():
    out = make_service(bm25=False).search("speech recognition of audio")
    assert out.hits[0].doc_id == "US-3-B2" and out.hits[0].keyword_rank is None


def test_same_applicant_badge_uses_name_normalisation():
    svc = make_service()
    hits = {h.doc_id: h for h in svc.search("battery cooling images speech", top_k=3).hits}
    assert svc.is_same_applicant("Acme Corp.", hits["US-1-B2"])
    assert svc.is_same_applicant("acme", hits["US-3-B2"])          # "ACME Corporation"
    assert not svc.is_same_applicant("Acme", hits["US-2-B2"])
    assert not svc.is_same_applicant("", hits["US-1-B2"])


def test_real_cases_and_cited_patents():
    svc = make_service()
    cases = svc.real_cases()
    assert [c["id"] for c in cases] == ["US-2023-A1"] and cases[0]["year"] == "2022"
    cited = svc.cited_patents("US-2023-A1", ["US-1-B2", "US-3-B2"])
    assert [(c.doc_id, c.source, c.same_applicant, c.rank) for c in cited] == [
        ("US-1-B2", "examiner", True, 1), ("US-2-B2", "applicant", False, None)]


def test_warm_up_runs():
    make_service().warm_up()


def test_explain_and_optional_llm():
    svc = make_service(llm=FakeLLM())
    claim = ("A battery system comprising: a battery pack with a plurality of cells arranged in rows; "
             "a cooling plate through which a liquid coolant flows; and a housing that holds the battery "
             "pack and the plate together.")
    ex = svc.explain("liquid coolant flows", claim)
    assert len(ex["sentences"]) == 4                     # long claim split at ':' and ';'
    assert ex["highlighted"][0].startswith("a cooling plate")
    assert svc.llm_configured and svc.analyse("q", "p") == "analysis of q"
    assert not make_service().llm_configured and make_service().analyse("q", "p") is None


def test_demo_config_loads_and_lists_real_cases():
    cfg = load_config()
    assert cfg.retriever.dense_model == "Qwen/Qwen3-Embedding-0.6B"
    assert cfg.retriever.query_instruction.endswith("\nQuery:")
    assert cfg.corpus.embeddings_file == "embeddings/qwen3-0.6b.npy"
    assert len(cfg.real_cases) == 16 and len(set(cfg.real_cases)) == 16


def test_unknown_setting_is_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("search:\n  top_kk: 3\n")
    with pytest.raises(ValueError):
        load_config(p)


def test_llm_provider_is_built_from_settings(monkeypatch):
    from patentsearch.config import LLMConfig
    from patentsearch.llm import make_llm_provider

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    provider = make_llm_provider(LLMConfig())           # imports the Groq module
    assert provider is not None and not provider.is_configured
    assert make_llm_provider(LLMConfig(provider="none")) is None
