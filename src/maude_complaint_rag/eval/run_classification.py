from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from maude_complaint_rag.eval.classification_metrics import acc_at_n, macro_acc_at_1
from maude_complaint_rag.retrieval.dense import DenseRetriever
from maude_complaint_rag.tasks.classify import TfidfLogReg, knn_vote, majority


def main(corpus=Path("data/processed/corpus.parquet"), k=10):
    df = pd.read_parquet(corpus)
    docs = df[df["split"] == "index"].reset_index(drop=True)
    train = docs[docs["has_labels"]].reset_index(drop=True)
    test = df[(df["split"] == "test") & df["has_labels"]].reset_index(drop=True)

    labels = [list(x) for x in test["labels"]]
    texts = test["text"].tolist()

    retriever = DenseRetriever()
    retriever.index(docs["text"].tolist())
    retrieved = retriever.search(texts, k)

    preds = {
        "majority": majority(list(train["labels"]), len(test)),
        "tfidf-logreg": TfidfLogReg().fit(train["text"].tolist(), list(train["labels"])).predict(texts),
        f"knn-vote ({retriever.name}, k={k})": knn_vote(retrieved, [list(x) for x in docs["labels"]]),
    }

    rows = [
        {
            "method": name,
            "acc@1": acc_at_n(p, labels, 1),
            "acc@3": acc_at_n(p, labels, 3),
            "macro acc@1": macro_acc_at_1(p, labels),
        }
        for name, p in preds.items()
    ]
    table = pd.DataFrame(rows)
    print(table.to_markdown(index=False, floatfmt=".3f"))

    out = Path("results") / f"classification_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()