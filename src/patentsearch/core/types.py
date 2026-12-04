"""Shared data types used by the search service and the interface."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PatentHit:
    """One patent in a search result, with the passage that matched best."""

    rank: int
    doc_id: str
    title: str
    assignees: str
    url: str | None
    filing_date: int | None
    cpc: str
    score: float                    # fused score (reciprocal rank fusion)
    passage_section: str            # abstract / independent_claim / dependent_claims
    passage_label: str              # e.g. "Claim 1", "Claims 2-5"
    passage_text: str
    dense_rank: int | None = None   # rank in the semantic ranking (None = not in its top list)
    keyword_rank: int | None = None # rank in the BM25 ranking
