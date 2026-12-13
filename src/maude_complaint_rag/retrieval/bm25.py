from __future__ import annotations

import bm25s
import numpy as np


class BM25Retriever:
    name = "bm25"

    def __init__(self, k1=1.5, b=0.75):
        self.model = bm25s.BM25(k1=k1, b=b)

    def index(self, texts):
        self.model.index(bm25s.tokenize(texts, stopwords="en"))

    def search(self, queries, k):
        doc_idx, _ = self.model.retrieve(bm25s.tokenize(queries, stopwords="en"), k=k)
        return np.asarray(doc_idx)