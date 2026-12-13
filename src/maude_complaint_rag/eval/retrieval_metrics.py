from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def relevance_matrix(query_labels, doc_labels, retrieved):
    return np.array([[bool(q & doc_labels[d]) for d in row] for q, row in zip(query_labels, retrieved)])


def compute_metrics(rel, ks=(1, 5, 10)):
    out: dict[str, float] = {"n_queries": int(len(rel))}
    for k in ks:
        out[f"hit@{k}"] = float(rel[:, :k].any(axis=1).mean())
        out[f"p@{k}"] = float(rel[:, :k].mean())
    first_rank = np.where(rel.any(axis=1), rel.argmax(axis=1) + 1, np.inf)
    out[f"mrr@{rel.shape[1]}"] = float((1.0 / first_rank).mean())
    return out


def macro_hit(rel, groups, k=10, min_count=20):
    groups = np.asarray(groups)
    hits = rel[:, :k].any(axis=1)
    per_group = [hits[groups == g].mean() for g in np.unique(groups) if (groups == g).sum() >= min_count]
    return float(np.mean(per_group))