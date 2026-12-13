from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from maude_complaint_rag.eval.retrieval_metrics import compute_metrics, macro_hit, relevance_matrix
from maude_complaint_rag.retrieval.base import RandomRetriever
from maude_complaint_rag.retrieval.bm25 import BM25Retriever

def _dense(args):
    from maude_complaint_rag.retrieval.dense import DenseRetriever

    return DenseRetriever(args.model)

def _hybrid(args):
    from maude_complaint_rag.retrieval.hybrid import HybridRetriever

    return HybridRetriever([BM25Retriever(), _dense(args)])


RETRIEVERS = {
    "random": lambda args: RandomRetriever(),
    "bm25": lambda args: BM25Retriever(),
    "dense": _dense,
    "hybrid": _hybrid,
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retriever", choices=RETRIEVERS, default="bm25")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    args = parser.parse_args()

    df = pd.read_parquet(args.corpus)
    docs = df[df["split"] == "index"].reset_index(drop=True)
    queries = df[(df["split"] == "test") & df["has_labels"]].reset_index(drop=True)

    retriever = RETRIEVERS[args.retriever](args)
    retriever.index(docs["text"].tolist())
    retrieved = retriever.search(queries["text"].tolist(), args.k)

    rel = relevance_matrix(
        [set(x) for x in queries["labels"]], [set(x) for x in docs["labels"]], retrieved
    )
    novel = queries["is_novel"].to_numpy()
    results = {
        "all": compute_metrics(rel),
        "novel": compute_metrics(rel[novel]),
        "macro_hit@10": macro_hit(rel, [x[0] for x in queries["labels"]], k=10),
    }

    run_dir = args.out_dir / f"{retriever.name}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps({"args": vars(args) | {"corpus": str(args.corpus), "out_dir": str(args.out_dir)}, **results}, indent=2))

    print(pd.DataFrame({"all": results["all"], "novel": results["novel"]}).round(3))
    print(f"macro_hit@10: {results['macro_hit@10']:.3f}")


if __name__ == "__main__":
    main()