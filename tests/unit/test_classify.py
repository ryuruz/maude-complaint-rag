import numpy as np
import pytest

from maude_complaint_rag.eval.classification_metrics import acc_at_n, macro_acc_at_1
from maude_complaint_rag.tasks.classify import knn_vote


def test_knn_vote_weights_by_rank():
    doc_labels = [["Break"], ["Crack"], ["Crack"]]
    # Break: 1/1 = 1.0, Crack: 1/2 + 1/3 = 0.83
    assert knn_vote(np.array([[0, 1, 2]]), doc_labels) == [["Break", "Crack"]]


def test_knn_vote_ignores_unlabeled_docs():
    assert knn_vote(np.array([[0, 1]]), [[], ["Leak"]]) == [["Leak"]]


def test_acc_at_n_multilabel():
    preds = [["A", "B"], ["C", "D"]]
    labels = [["B"], ["E"]]
    assert acc_at_n(preds, labels, 1) == 0.0
    assert acc_at_n(preds, labels, 2) == pytest.approx(0.5)


def test_macro_acc_at_1():
    preds = [["A"], ["A"], ["B"]]
    labels = [["A"], ["A"], ["C"]]
    assert macro_acc_at_1(preds, labels, min_count=1) == pytest.approx(0.5)