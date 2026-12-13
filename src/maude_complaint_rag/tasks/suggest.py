from __future__ import annotations

import numpy as np

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field

from maude_complaint_rag.llm.base import LLMClient, LLMError

# v1
# SYSTEM_PROMPT = """\ 
# You assist a medical device complaint investigator.
# Assign FDA device problem codes to a NEW complaint report.

# Rules:
# - Choose only from CANDIDATE CODES, copied exactly.
# - Every chosen code must be supported by at least one SIMILAR PAST REPORT; cite its report id.
# - Return at most 3 codes, most likely first.
# - If the new report does not describe a device problem that the evidence clearly supports,
#   set abstain to true and return no codes.
# - Keep each rationale to one short sentence."""

SYSTEM_PROMPT = """\
You assist a medical device complaint investigator.
Assign FDA device problem codes to a NEW complaint report.

Rules:
- Choose only from CANDIDATE CODES, copied exactly.
- Every chosen code must be supported by at least one SIMILAR PAST REPORT; cite its report id.
- Return 1 to 3 codes ranked by likelihood. Add a second or third code when the report
  describes more than one problem, or when it is ambiguous between candidates.
- If the new report does not describe a device problem that the evidence clearly supports,
  set abstain to true and return no codes.
- Keep each rationale under 15 words."""

MAX_CODES = 3
PROMPT_VERSION = "v2"


class CodeSuggestion(BaseModel):
    code: str = Field(description="One of the candidate codes, copied exactly")
    evidence_ids: list[str] = Field(description="Report ids of similar past reports supporting it")
    rationale: str = Field(description="One short sentence")


class Suggestion(BaseModel):
    abstain: bool
    codes: list[CodeSuggestion] = Field(default_factory=list)


@dataclass
class Evidence:
    report_id: str
    text: str
    codes: list[str]


@dataclass
class SuggestResult:
    codes: list[str]
    suggestion: Suggestion | None
    status: str
    n_calls: int
    error: str | None = None


def _truncate(text, max_words):
    words = text.split()
    return " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")


def build_prompt(query, evidence, candidates):
    reports = "\n\n".join(
        f"[report {e.report_id}] codes: {'; '.join(e.codes) or 'none'}\n{_truncate(e.text, 120)}"
        for e in evidence
    )
    cands = "\n".join(f"- {c}" for c in candidates)
    return (
        f"NEW REPORT:\n{_truncate(query, 200)}\n\n"
        f"SIMILAR PAST REPORTS:\n{reports}\n\n"
        f"CANDIDATE CODES:\n{cands}"
    )


def validate(s: Suggestion, candidates, evidence_ids):
    if s.abstain:
        return []
    errors = [] if s.codes else ["abstain is false but no codes were given"]
    for c in s.codes:
        if c.code not in candidates:
            errors.append(f"code not in candidates: {c.code!r}")
        if not c.evidence_ids:
            errors.append(f"no evidence cited for {c.code!r}")
        if unknown := set(c.evidence_ids) - evidence_ids:
            errors.append(f"unknown report ids for {c.code!r}: {sorted(unknown)}")
    return errors


def suggest_codes(llm: LLMClient,query,evidence,candidates,max_attempts = 2):
    user = build_prompt(query, evidence, candidates)
    cand_set = set(candidates)
    ev_ids = {e.report_id for e in evidence}
    s: Suggestion | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            s = llm.generate(SYSTEM_PROMPT, user, Suggestion)
        except LLMError as e:
            return SuggestResult([], None, "error", attempt, error=str(e)[:300])

        errors = validate(s, cand_set, ev_ids)
        if not errors:
            if s.abstain:
                return SuggestResult([], s, "abstained", attempt)
            return SuggestResult([c.code for c in s.codes][:MAX_CODES], s, "answered", attempt)

        user += "\n\nYour previous answer was invalid:\n- " + "\n- ".join(errors) + "\nAnswer again."

    return SuggestResult([], s, "invalid", max_attempts)

def select_evidence(scores, doc_labels, candidates, n_top= 3,):
    order = np.argsort(-scores)
    chosen = [int(d) for d in order[:n_top]]
    covered = {c for d in chosen for c in doc_labels[d]}
    for code in candidates:
        if code in covered:
            continue
        for d in order:
            if code in doc_labels[d]:
                chosen.append(int(d))
                covered.update(doc_labels[d])
                break
    return chosen

def rerank_by_prior(codes, prior_ranking):
    n = len(prior_ranking)
    return sorted(
        codes,
        key=lambda c: (prior_ranking.index(c) if c in prior_ranking else n, codes.index(c)),
    )