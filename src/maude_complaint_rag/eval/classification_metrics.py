from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence


def acc_at_n(preds, labels, n):
    hits = [bool(set(p[:n]) & set(y)) for p, y in zip(preds, labels)]
    return sum(hits) / len(hits)


def macro_acc_at_1(preds, labels,min_count=20):
    groups: dict[str, list[bool]] = defaultdict(list)
    for p, y in zip(preds, labels):
        groups[y[0]].append(bool(p) and p[0] in y)
    per_group = [sum(v) / len(v) for v in groups.values() if len(v) >= min_count]
    return sum(per_group) / len(per_group)