import math

import pytest

from patentsearch.eval.stats import (
    content_terms, holm, jaccard, paired_bootstrap_ci, rrf, term_coverage,
)


def test_paired_bootstrap_ci_contains_mean_and_drops_nan():
    a = [0.5, 0.6, 0.7, float("nan")]
    b = [0.4, 0.4, 0.5, 0.9]
    mean, lo, hi = paired_bootstrap_ci(a, b, n_boot=2000)
    assert mean == pytest.approx(0.1666667, rel=1e-4)
    assert lo <= mean <= hi


def test_holm_adjustment():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)      # monotone: not below the previous


def test_rrf_rewards_agreement():
    fused = rrf([{"q": ["A", "B", "C"]}, {"q": ["B", "A", "D"]}], k=60, top=3)
    assert set(fused["q"][:2]) == {"A", "B"}
    assert len(fused["q"]) == 3


def test_content_terms_and_overlap():
    q = content_terms("A method comprising training a neural network using gradients.")
    assert q == {"training", "neural", "network", "gradients"}
    d = content_terms("The neural network is trained; gradients are computed.")
    assert term_coverage(q, d) == pytest.approx(0.75)
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    stemmed = content_terms("training trained", stem=lambda w: w[:5])
    assert stemmed == {"train"}
