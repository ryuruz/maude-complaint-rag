from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from maude_complaint_rag.eval.classification_metrics import acc_at_n
from maude_complaint_rag.llm.anthropic_client import AnthropicClient
from maude_complaint_rag.llm.base import CachedLLM
from maude_complaint_rag.retrieval.dense import DenseRetriever
from maude_complaint_rag.tasks.classify import TfidfLogReg, knn_vote
from maude_complaint_rag.tasks.suggest import Evidence, suggest_codes, PROMPT_VERSION, select_evidence, rerank_by_prior

PRICE_PER_M = {"input": 0.10, "output": 0.50} 


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--k", type=int, default=10)
    # parser.add_argument("--n-evidence", type=int, default=5)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.parquet"))
    parser.add_argument("--evidence", choices=["top", "per-code"], default="per-code")
    args = parser.parse_args()

    df = pd.read_parquet(args.corpus)
    docs = df[df["split"] == "index"].reset_index(drop=True)
    train = docs[docs["has_labels"]]
    test = (
        df[(df["split"] == "test") & df["has_labels"]]
        .sample(n=args.n, random_state=args.seed)
        .reset_index(drop=True)
    )
    texts = test["text"].tolist()
    labels = [list(x) for x in test["labels"]]
    doc_labels = [list(x) for x in docs["labels"]]

    retriever = DenseRetriever()
    retriever.index(docs["text"].tolist())
    retrieved = retriever.search(texts, args.k)
    scores = retriever.score(texts)
    knn = knn_vote(retrieved, doc_labels, top_n=5)
    lr = TfidfLogReg().fit(train["text"].tolist(), [list(x) for x in train["labels"]])
    lr_preds = lr.predict(texts, top_n=3)

    client = AnthropicClient(args.model)
    llm = CachedLLM(client)
    records = []
    for i in tqdm(range(len(test)), desc="llm"):
        candidates = list(dict.fromkeys(knn[i] + lr_preds[i]))
        if args.evidence == "top":
            ev_idx = [int(d) for d in retrieved[i][:5]]
        else:
            ev_idx = select_evidence(scores[i], doc_labels, candidates)
        evidence = [
            Evidence(str(docs["mdr_report_key"].iloc[d]), docs["text"].iloc[d], doc_labels[d])
            for d in ev_idx
        ]
        res = suggest_codes(llm, texts[i], evidence, candidates)
        records.append(
            {
                "mdr_report_key": str(test["mdr_report_key"].iloc[i]),
                "labels": labels[i],
                "candidates": candidates,
                "evidence": {e.report_id: e.codes for e in evidence},
                "status": res.status,
                "n_calls": res.n_calls,
                "pred": res.codes,
                "suggestion": res.suggestion.model_dump() if res.suggestion else None,
                "error": res.error,
                "lr_pred": lr_preds[i],
                "knn_pred": knn[i],
            }
        )

    llm_preds = [r["pred"] for r in records]
    fallback = [p or lr_preds[i] for i, p in enumerate(llm_preds)]
    llm_lr_rank = [rerank_by_prior(p, lr_preds[i]) for i, p in enumerate(llm_preds)]
    methods = {
        "tfidf-logreg": lr_preds,
        "knn-vote": knn,
        "llm": llm_preds,
        "llm+lr-rank": llm_lr_rank,
        "llm+fallback": fallback,
    }

    table = pd.DataFrame(
        [
            {"method": m, "acc@1": acc_at_n(p, labels, 1), "acc@3": acc_at_n(p, labels, 3)}
            for m, p in methods.items()
        ]
    )

    answered = [r for r in records if r["status"] == "answered"]
    pairs = [
        code["code"] in r["evidence"].get(eid, [])
        for r in answered
        for code in r["suggestion"]["codes"]
        for eid in code["evidence_ids"]
    ]
    extra = {
        "n": len(records),
        "candidate_recall": sum(bool(set(r["candidates"]) & set(r["labels"])) for r in records)
        / len(records),
        "status": dict(Counter(r["status"] for r in records)),
        "coverage": len(answered) / len(records),
        "selective_acc@1": (
            acc_at_n([r["pred"] for r in answered], [r["labels"] for r in answered], 1)
            if answered
            else None
        ),
        "citation_precision": sum(pairs) / len(pairs) if pairs else None,
        "mean_calls": sum(r["n_calls"] for r in records) / len(records),
        "cache": {"hits": llm.hits, "misses": llm.misses},
        "tokens": {"input": client.input_tokens, "output": client.output_tokens},
        "est_cost_usd": round(
            client.input_tokens / 1e6 * PRICE_PER_M["input"]
            + client.output_tokens / 1e6 * PRICE_PER_M["output"],
            4,
        ),
        "prompt_version": PROMPT_VERSION,
        "evidence_mode": args.evidence,
    }

    print(table.to_markdown(index=False, floatfmt=".3f"))
    print(json.dumps(extra, indent=2))

    run_dir = Path("results") / f"suggest_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(
        json.dumps({"args": {**vars(args), "corpus": str(args.corpus)}, "table": table.to_dict("records"), **extra}, indent=2)
    )
    with (run_dir / "predictions.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()