from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from maude_complaint_rag.retrieval.base import top_k_indices

CACHE_DIR = Path("data/cache")


class DenseRetriever:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5", batch_size=64):
        self.model_name = model_name
        self.name = f"dense-{model_name.split('/')[-1]}"
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size
        self.doc_emb: np.ndarray | None = None

    def _encode(self, texts):
        key = hashlib.md5((self.model_name + "\x00".join(texts)).encode()).hexdigest()[:16]
        path = CACHE_DIR / f"{key}.npy"
        if path.exists():
            return np.load(path)
        emb = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        return emb

    def index(self, texts):
        self.doc_emb = self._encode(texts)

    def search(self, queries, k, chunk=1024):
        assert self.doc_emb is not None, "call index() first"
        q = self._encode(queries)
        return np.vstack(
            [top_k_indices(q[i : i + chunk] @ self.doc_emb.T, k) for i in range(0, len(q), chunk)]
        )
    
    def score(self, queries):
        assert self.doc_emb is not None, "call index() first"
        return self._encode(queries) @ self.doc_emb.T