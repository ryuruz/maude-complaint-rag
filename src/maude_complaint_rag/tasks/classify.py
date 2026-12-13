from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def knn_vote(retrieved, doc_labels, top_n=3):
    preds = []
    for row in retrieved:
        scores: Counter[str] = Counter()
        for rank, doc in enumerate(row, start=1):
            for code in doc_labels[doc]:
                scores[code] += 1.0 / rank
        preds.append([code for code, _ in scores.most_common(top_n)])
    return preds


def majority(train_labels, n_queries, top_n=3):
    counts = Counter(code for labels in train_labels for code in labels)
    top = [code for code, _ in counts.most_common(top_n)]
    return [top] * n_queries


class TfidfLogReg:
    def __init__(self, min_examples=5):
        self.min_examples = min_examples
        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=1000, C=5.0),
        )

    def fit(self, texts, labels):
        primary = [lab[0] for lab in labels]
        counts = Counter(primary)
        keep = [i for i, y in enumerate(primary) if counts[y] >= self.min_examples]
        self.model.fit([texts[i] for i in keep], [primary[i] for i in keep])
        return self

    def predict(self, texts, top_n=3) -> list[list[str]]:
        proba = self.model.predict_proba(texts)
        classes = self.model.classes_
        top = np.argsort(-proba, axis=1)[:, :top_n]
        return [[classes[j] for j in row] for row in top]