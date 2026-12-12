import pandas as pd

from maude_complaint_rag.data.clean import (
    build_corpus,
    clean_text,
    is_uninformative,
    label_codes,
)


def test_clean_text_removes_redaction_and_lowercases():
    assert clean_text("(B)(4). DEVICE  BROKE.") == ". device broke."


def test_is_uninformative():
    assert is_uninformative("see attached user facility medwatch.")
    assert is_uninformative("light off.")
    assert not is_uninformative("light did not turn on.")


def test_label_codes_drops_noise():
    assert label_codes(["Break", "Insufficient Device Problem Information"]) == ["Break"]


def test_build_corpus_split_and_novelty():
    df = pd.DataFrame(
        {
            "event_text": [
                "IT WAS REPORTED THAT THERE WAS LOSS OF IMAGE.",
                "IT WAS REPORTED THAT THERE WAS LOSS OF IMAGE.",
                "THE BALLOON DEFLATED DURING THE PROCEDURE.",
            ],
            "problem_codes": [["No Display/Image"], ["No Display/Image"], ["Inflation Problem"]],
            "date_received": pd.to_datetime(["2023-01-01", "2025-01-01", "2025-02-01"]),
        }
    )
    out = build_corpus(df)
    assert out["split"].tolist() == ["index", "test", "test"]
    assert out["is_novel"].tolist() == [False, False, True]
