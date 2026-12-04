"""
The patent corpus the demo searches: patents, passages, passage
embeddings, and (optionally) the benchmark queries and relevance labels
used by the "Try a real case" view.

The files are the ones released as the G06N Prior-Art Benchmark
(see benchmark/README.md). They are read either from a Hugging Face
dataset or from a local folder with the same layout:

    patents.parquet  passages.parquet  queries.parquet  qrels.parquet
    embeddings/<model>.npy
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from patentsearch.config import CorpusConfig


@dataclass
class PatentCorpus:
    patents: pd.DataFrame          # indexed by publication_number
    doc_ids: np.ndarray            # publication number of each patent, in passage order
    starts: np.ndarray             # first passage row of each patent (passages are grouped by patent)
    passage_doc: np.ndarray        # index into doc_ids for every passage
    passage_section: np.ndarray
    passage_label: np.ndarray
    passage_text: np.ndarray
    embeddings: np.ndarray         # float32, one L2-normalised row per passage
    queries: pd.DataFrame | None = None   # benchmark queries, indexed by publication_number
    qrels: pd.DataFrame | None = None     # benchmark relevance labels

    @property
    def n_patents(self) -> int:
        return len(self.doc_ids)

    @property
    def n_passages(self) -> int:
        return len(self.passage_text)

    def passages_of(self, doc_index: int) -> range:
        end = self.starts[doc_index + 1] if doc_index + 1 < len(self.starts) else self.n_passages
        return range(int(self.starts[doc_index]), int(end))

    def document_texts(self) -> list[str]:
        """Abstract and claims of each patent as one text, in doc_ids order."""
        return [" ".join(self.passage_text[r.start:r.stop]) for r in map(self.passages_of, range(self.n_patents))]


def from_frames(patents: pd.DataFrame, passages: pd.DataFrame, embeddings: np.ndarray,
                queries: pd.DataFrame | None = None, qrels: pd.DataFrame | None = None) -> PatentCorpus:
    """Build a corpus from data frames; passages and embeddings share row order."""
    if len(passages) != len(embeddings):
        raise ValueError(f"{len(passages)} passages but {len(embeddings)} embedding rows")
    passages = passages.reset_index(drop=True)
    # Group the passages of each patent together (stable, so document order is kept)
    order = np.argsort(pd.Categorical(passages["publication_number"]).codes, kind="stable")
    passages = passages.iloc[order].reset_index(drop=True)
    embeddings = np.ascontiguousarray(embeddings[order], dtype=np.float32)

    pub = passages["publication_number"].to_numpy()
    change = np.r_[True, pub[1:] != pub[:-1]]
    starts = np.flatnonzero(change)
    doc_ids = pub[starts]
    passage_doc = np.cumsum(change) - 1

    patents = patents.set_index("publication_number", drop=False)
    missing = set(doc_ids) - set(patents.index)
    if missing:
        raise ValueError(f"{len(missing)} passage patents are missing from the patents table")
    return PatentCorpus(
        patents=patents, doc_ids=doc_ids, starts=starts, passage_doc=passage_doc,
        passage_section=passages["section"].to_numpy(), passage_label=passages["label"].to_numpy(),
        passage_text=passages["text"].to_numpy(), embeddings=embeddings,
        queries=None if queries is None else queries.set_index("publication_number", drop=False),
        qrels=qrels,
    )


def _resolve(cfg: CorpusConfig) -> Path:
    """Local folder holding the files: downloaded from the Hub if needed."""
    source = cfg.source
    local_dir = os.environ.get("PATENTSEARCH_DATA_DIR") or cfg.local_dir
    if local_dir:
        source = "local"
    if source == "local":
        if not local_dir:
            raise ValueError("corpus.source is 'local' but no local_dir / PATENTSEARCH_DATA_DIR is set")
        return Path(local_dir)
    if source != "hub":
        raise ValueError(f"Unknown corpus source: {source!r}")

    repo_id = os.environ.get("PATENTSEARCH_DATASET") or cfg.repo_id
    if not repo_id:
        raise ValueError("Set corpus.repo_id in the config or the PATENTSEARCH_DATASET environment variable")
    from huggingface_hub import snapshot_download

    # HF_TOKEN (a Space secret) is only needed while the dataset is private.
    path = snapshot_download(
        repo_id, repo_type="dataset", token=os.environ.get("HF_TOKEN") or None,
        allow_patterns=["patents.parquet", "passages.parquet", "queries.parquet",
                        "qrels.parquet", cfg.embeddings_file],
    )
    return Path(path)


def load_corpus(cfg: CorpusConfig) -> PatentCorpus:
    root = _resolve(cfg)
    patents = pd.read_parquet(root / "patents.parquet")
    passages = pd.read_parquet(root / "passages.parquet", columns=["publication_number", "section", "label", "text"])
    embeddings = np.load(root / cfg.embeddings_file)
    queries = pd.read_parquet(root / "queries.parquet") if (root / "queries.parquet").exists() else None
    qrels = pd.read_parquet(root / "qrels.parquet") if (root / "qrels.parquet").exists() else None
    corpus = from_frames(patents, passages, embeddings, queries, qrels)
    print(f"Loaded {corpus.n_patents:,} patents and {corpus.n_passages:,} passages from {root}", flush=True)
    return corpus
