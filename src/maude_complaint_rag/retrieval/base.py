from __future__ import annotations

from typing import Protocol

import numpy as np


class Retriever(Protocol):
    name: str

    def index(self, texts) -> None: ...

    def search(self, queries, k) -> np.ndarray: ...


class RandomRetriever:
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n_docs = 0

    def index(self, texts):
        self.n_docs = len(texts)

    def search(self, queries, k) -> np.ndarray:
        return np.stack([self.rng.choice(self.n_docs, k, replace=False) for _ in queries])

def top_k_indices(scores, k):
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
    return np.take_along_axis(top, order, axis=1)