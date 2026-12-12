from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

NOISE_CODES = frozenset(
    {
        "Adverse Event Without Identified Device or Use Problem",
        "Insufficient Device Problem Information",
    }
)
MIN_WORDS = 5
TEST_YEAR = 2025

_REDACTION = re.compile(r"\(b\)\(\d\)", re.IGNORECASE)
_ADMIN = re.compile(r"medwatch|see attached", re.IGNORECASE)
_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")


def clean_text(text):
    text = _REDACTION.sub(" ", text.lower())
    return _SPACES.sub(" ", text).strip()


def normalize_for_dedup(text):
    return _SPACES.sub(" ", _DIGITS.sub(" ", text)).strip()


def is_uninformative(text):
    n_words = len(text.split())
    return n_words < MIN_WORDS or (n_words < 15 and bool(_ADMIN.search(text)))


def label_codes(codes):
    return [c for c in codes if c not in NOISE_CODES]


def build_corpus(df):
    df = df.copy()
    df["text"] = df["event_text"].map(clean_text)
    df = df[~df["text"].map(is_uninformative)].reset_index(drop=True)

    df["labels"] = df["problem_codes"].map(lambda c: label_codes(list(c)))
    df["has_labels"] = df["labels"].str.len() > 0
    df["split"] = (df["date_received"].dt.year == TEST_YEAR).map({True: "test", False: "index"})

    key = df["text"].map(normalize_for_dedup)
    index_keys = set(key[df["split"] == "index"])
    df["is_novel"] = (df["split"] == "test") & ~key.isin(index_keys)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inp", type=Path, default=Path("data/processed/reports.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/corpus.parquet"))
    args = parser.parse_args()

    df = build_corpus(pd.read_parquet(args.inp))
    df.to_parquet(args.out, index=False)

    test = df[df["split"] == "test"]
    print(f"corpus: {len(df)} | index: {(df.split == 'index').sum()} | test: {len(test)}")

    n_labeled = int(test.has_labels.sum())
    n_novel = int((test.has_labels & test.is_novel).sum())
    print(f"test with labels: {n_labeled} | novel: {n_novel}")

if __name__ == "__main__":
    main()
