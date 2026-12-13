import numpy as np
import pytest

from maude_complaint_rag.eval.retrieval_metrics import compute_metrics, macro_hit, relevance_matrix


def test_relevance_matrix_label_overlap():
    rel = relevance_matrix([{"a"}], [{"b"}, {"a", "c"}], np.array([[0, 1]]))
    assert rel.tolist() == [[False, True]]


def test_compute_metrics():
    rel = np.array([[False, True, False], [False, False, False], [True, False, False]])
    m = compute_metrics(rel, ks=(1, 3))
    assert m["hit@1"] == pytest.approx(1 / 3)
    assert m["hit@3"] == pytest.approx(2 / 3)
    assert m["mrr@3"] == pytest.approx((1 / 2 + 0 + 1) / 3)


def test_macro_hit_averages_groups_equally():
    rel = np.array([[True], [True], [True], [False]])
    assert macro_hit(rel, ["x", "x", "x", "y"], k=1, min_count=1) == pytest.approx(0.5)