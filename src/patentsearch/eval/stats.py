"""
Statistics and analysis helpers for the study: paired bootstrap confidence
intervals, Holm correction, reciprocal rank fusion, and word overlap
between a query claim and a cited patent.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import numpy as np


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000,
                        alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (a - b) over paired values and its (1 - alpha) bootstrap CI.
    Pairs with a missing value are dropped."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = ~(np.isnan(a) | np.isnan(b))
    d = a[keep] - b[keep]
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[key] = running
    return out


def rrf(runs: Iterable[dict[str, list[str]]], k: int = 60, top: int = 100) -> dict[str, list[str]]:
    """Reciprocal rank fusion: score(d) = sum over runs of 1 / (k + rank)."""
    runs = list(runs)
    fused = {}
    for qid in set().union(*(r.keys() for r in runs)):
        scores: dict[str, float] = {}
        for r in runs:
            for rank, doc in enumerate(r.get(qid, []), start=1):
                scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
        fused[qid] = [d for d, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:top]]
    return fused


# General English stop words plus patent boilerplate that appears in almost
# every claim, so overlap reflects technical vocabulary.
STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each either few for from further had has
have having he her here hers him his how i if in into is it its itself just may me might more most
must my no nor not now of off on once only or other our out over own same she should so some such
than that the their them then there these they this those through to too under until up upon very
via was we were what when where which while who whom why will with within without would you your
claim claims claimed wherein whereby comprising comprises comprise comprised including includes include
consisting said thereof therein thereto method methods system systems apparatus device devices medium
media non transitory computer readable storage one two first second third plurality least configured
based using used use according set sets respective respectively further each having
""".split())

_TOKEN = re.compile(r"[a-z][a-z0-9\-]{2,}")


def content_terms(text: str | None, stem=None) -> set[str]:
    """Lower-cased content words (3+ chars), stop words and patent boilerplate
    removed, optionally stemmed with a function `stem(word) -> str`."""
    words = (w.strip("-") for w in _TOKEN.findall((text or "").lower()))
    words = [w for w in words if w and w not in STOPWORDS]
    return {stem(w) for w in words} if stem else set(words)


def term_coverage(query_terms: set[str], doc_terms: set[str]) -> float:
    """Share of the query's content words that also appear in the document."""
    return len(query_terms & doc_terms) / len(query_terms) if query_terms else 0.0


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0
