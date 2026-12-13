from __future__ import annotations

from collections import defaultdict

import numpy as np

from maude_complaint_rag.retrieval.base import Retriever


def rrf_fuse(rankings, k, c=60):
    n_queries = rankings[0].shape[0]
    fused = np.empty((n_queries, k), dtype=np.int64)
    for i in range(n_queries):
        scores: dict[int, float] = defaultdict(float)
        for ranking in rankings:
            for rank, doc in enumerate(ranking[i]):
                scores[int(doc)] += 1.0 / (c + rank + 1)
        fused[i] = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
    return fused


class HybridRetriever:
    def __init__(self, retrievers, depth=100, c=60):
        self.retrievers = retrievers
        self.depth = depth
        self.c = c
        self.name = "hybrid-" + "+".join(r.name for r in retrievers)

    def index(self, texts):
        for r in self.retrievers:
            r.index(texts)

    def search(self, queries, k):
        depth = max(self.depth, k)
        return rrf_fuse([r.search(queries, depth) for r in self.retrievers], k, self.c)