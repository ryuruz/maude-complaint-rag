import numpy as np

from maude_complaint_rag.retrieval.hybrid import rrf_fuse


def test_rrf_prefers_docs_ranked_high_by_both():
    bm25 = np.array([[0, 1, 2]])
    dense = np.array([[2, 0, 1]])
    assert rrf_fuse([bm25, dense], k=3).tolist() == [[0, 2, 1]]


def test_rrf_includes_docs_found_by_only_one_retriever():
    fused = rrf_fuse([np.array([[0, 1]]), np.array([[2, 3]])], k=4)
    assert set(fused[0]) == {0, 1, 2, 3}