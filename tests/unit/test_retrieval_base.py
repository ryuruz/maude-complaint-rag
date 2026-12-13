import numpy as np

from maude_complaint_rag.retrieval.base import top_k_indices


def test_top_k_indices_sorted_descending():
    scores = np.array([[0.1, 0.9, 0.5, 0.7], [0.3, 0.2, 0.8, 0.1]])
    assert top_k_indices(scores, 2).tolist() == [[1, 3], [2, 0]]