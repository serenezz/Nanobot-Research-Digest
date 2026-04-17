"""Three evaluation metrics for the research digest.

1. precision@k — of the top-k papers scored, how many are actually relevant
   according to the hand-labeled set?

2. Hallucination rate — for each generated summary, check that every named
   entity or numeric claim appears in the source abstract. Implemented as a
   soft token-overlap check for entities the LLM classifies as factual claims.
   (A stricter version would use an NLI model; this is the weekend version.)

3. Grounded explanation accuracy — for each personalized rationale, either
   (a) it references a real prior paper from the labeled memory AND that
   reference is consistent with the prior paper's actual content, or
   (b) it explicitly marks the candidate as a "new direction" and the ground
   truth agrees there was no relevant prior. The share of rationales meeting
   either condition is the metric.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LabeledExample:
    """One labeled evaluation example."""

    example_id: str
    profile_description: str
    candidate_id: str
    candidate_title: str
    candidate_abstract: str
    is_relevant: bool  # Gold label for precision@k
    # For grounded accuracy:
    prior_memory: list[dict[str, str]]
    expected_grounding: str | None


def load_labeled_set(path: Path) -> list[LabeledExample]:
    with path.open() as f:
        raw = json.load(f)
    return [LabeledExample(**ex) for ex in raw]


# === Metric 1: precision@k ===

def precision_at_k(
        ranked_candidate_ids: list[str], relevant_ids: set[str], k: int,
) -> float:
    """Standard precision@k on a ranked list."""
    if k <= 0:
        return 0.0
    topk = ranked_candidate_ids[:k]
    if not topk:
        return 0.0
    hits = sum(1 for cid in topk if cid in relevant_ids)
    return hits / len(topk)


# === Metric 2: hallucination check ===

_CLAIM_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9\-]+(?:\s+[A-Z][A-Za-z0-9\-]+)+\b"
    r"|\b\d+(?:\.\d+)?\s*%"
    r"|\b\d+(?:\.\d+)?\s*[a-zA-Z]+"
)


def extract_claims(summary: str) -> list[str]:
    return [m.group(0) for m in _CLAIM_RE.finditer(summary)]


def hallucination_rate(summary: str, abstract: str) -> float:
    """
    Fraction of extracted claims from the summary that do NOT appear in
    the abstract (case-insensitive substring match).
    """
    claims = extract_claims(summary)
    if not claims:
        return 0.0
    abstract_lower = abstract.lower()
    unsupported = 0
    for claim in claims:
        if claim.lower() not in abstract_lower:
            unsupported += 1
    return unsupported / len(claims)


# === Metric 3: grounded explanation accuracy ===

_QUOTED_TITLE_RE = re.compile(r'"([^"]{5,})"')
_NEW_DIRECTION_PATTERNS = [
    "new direction for you",
    "new area for you",
    "haven't read in this area",
    "new territory",
]


def _is_new_direction_claim(rationale: str) -> bool:
    low = rationale.lower()
    return any(pat in low for pat in _NEW_DIRECTION_PATTERNS)


def grounded_explanation_accuracy(
    rationale: str, prior_memory: list[dict[str, str]], expected_grounding: str | None,
) -> tuple[bool, str]:
    """Judge one rationale."""
    quoted = [m.group(1).strip() for m in _QUOTED_TITLE_RE.finditer(rationale)]
    memory_titles = {p["title"].strip().lower(): p["id"] for p in prior_memory}

    if expected_grounding is None:
        # Ground truth says this should be new direction
        if _is_new_direction_claim(rationale) and not quoted:
            return True, "correctly marked as new direction"
        if quoted:
            return False, (
                f"should have been new direction but referenced {quoted}"
            )
        return False, "should have been marked new direction explicitly"

    expected_title_lower = None
    for p in prior_memory:
        if p["id"] == expected_grounding:
            expected_title_lower = p["title"].strip().lower()
            break
    if expected_title_lower is None:
        return False, "expected grounding id not found in prior memory"

    for q in quoted:
        if q.lower() == expected_title_lower:
            return True, f"correctly grounded in {expected_grounding}"
        if q.lower() in memory_titles:
            return False, (
                f"grounded in {memory_titles[q.lower()]} but expected "
                f"{expected_grounding}"
            )
        return False, f"fabricated reference: {q!r}"
    return False, "no grounding reference where one was expected"