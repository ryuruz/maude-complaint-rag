import numpy as np

from maude_complaint_rag.llm.base import CachedLLM, FakeLLM, LLMError
from maude_complaint_rag.tasks.suggest import CodeSuggestion, Evidence, Suggestion, suggest_codes, select_evidence, rerank_by_prior

EVIDENCE = [
    Evidence("101", "loss of image", ["No Display/Image"]),
    Evidence("102", "scope broke", ["Break"]),
]
CANDIDATES = ["No Display/Image", "Break"]


def _s(code, ids, abstain= False):
    codes = [CodeSuggestion(code=code, evidence_ids=ids, rationale="r")] if code else []
    return Suggestion(abstain=abstain, codes=codes)


def test_valid_answer():
    res = suggest_codes(FakeLLM([_s("Break", ["102"])]), "q", EVIDENCE, CANDIDATES)
    assert (res.status, res.codes, res.n_calls) == ("answered", ["Break"], 1)


def test_retry_after_unknown_citation():
    llm = FakeLLM([_s("Break", ["999"]), _s("Break", ["102"])])
    res = suggest_codes(llm, "q", EVIDENCE, CANDIDATES)
    assert (res.status, res.n_calls) == ("answered", 2)


def test_code_outside_candidates_twice_is_invalid():
    llm = FakeLLM([_s("Crack", ["101"]), _s("Crack", ["101"])])
    res = suggest_codes(llm, "q", EVIDENCE, CANDIDATES)
    assert (res.status, res.codes) == ("invalid", [])


def test_model_abstains():
    res = suggest_codes(FakeLLM([_s(None, [], abstain=True)]), "q", EVIDENCE, CANDIDATES)
    assert (res.status, res.codes) == ("abstained", [])


def test_api_error_is_reported_not_raised():
    res = suggest_codes(FakeLLM([LLMError("boom")]), "q", EVIDENCE, CANDIDATES)
    assert res.status == "error"


def test_cached_llm_calls_model_once(tmp_path):
    inner = FakeLLM([_s("Break", ["102"])])
    llm = CachedLLM(inner, tmp_path)
    first = llm.generate("sys", "user", Suggestion)
    second = llm.generate("sys", "user", Suggestion)
    assert first == second and inner.calls == 1

def test_select_evidence_adds_best_doc_per_uncovered_candidate():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    doc_labels = [["A"], ["A"], ["A"], ["B"], ["B"]]
    # top-2 covers only A; best B doc is index 3; C has no doc and is skipped
    assert select_evidence(scores, doc_labels, ["A", "B", "C"], n_top=2) == [0, 1, 3]

def test_rerank_by_prior_keeps_code_set_and_uses_prior_order():
    assert rerank_by_prior(["A", "B", "C"], ["B", "X", "A"]) == ["B", "A", "C"]


def test_rerank_by_prior_empty():
    assert rerank_by_prior([], ["A"]) == []