"""Evaluation harness entry point.

Runs all three metrics against the labeled set and writes a markdown report.
Designed to be re-run on every change — if any metric regresses vs. the
previous run, the change should not ship.

Usage:
  python -m eval.run_eval

Reads:
  eval/labeled_set.json           — relevance labels for precision@k
  eval/grounded_set.json          — grounded explanation test set

Writes:
  eval/report.md                  — human-readable report
  eval/history.jsonl              — one-line-per-run numeric log for tracking
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .metrics import (
    LabeledExample,
    grounded_explanation_accuracy,
    hallucination_rate,
    load_labeled_set,
    precision_at_k,
)
from .report import render_report


EVAL_DIR = Path(__file__).parent
LABELED_PATH = EVAL_DIR / "labeled_set.json"
GROUNDED_PATH = EVAL_DIR / "grounded_set.json"
REPORT_PATH = EVAL_DIR / "report.md"
HISTORY_PATH = EVAL_DIR / "history.jsonl"


@dataclass
class ProfileEval:
    """A grouped set of labeled examples for one simulated profile."""

    profile_id: str
    profile_description: str
    categories: list[str]
    candidates: list[LabeledExample]


def _group_by_profile(examples: list[LabeledExample]) -> list[ProfileEval]:
    by_profile: dict[str, list[LabeledExample]] = {}
    for ex in examples:
        key = ex.profile_description
        by_profile.setdefault(key, []).append(ex)
    out = []
    for i, (desc, exs) in enumerate(by_profile.items()):
        out.append(
            ProfileEval(
                profile_id=f"profile_{i}",
                profile_description=desc,
                categories=[],
                candidates=exs,
            )
        )
    return out


def run_precision_eval() -> dict[str, Any]:
    """Run precision@k against the labeled relevance set."""
    from mcp_server.arxiv_client import Candidate
    from mcp_server.llm import LLMClient
    from mcp_server.memory import VectorMemory
    from mcp_server.profile import Profile, ProfileStore
    from mcp_server.scorer import score_candidates as run_score

    if not LABELED_PATH.exists():
        return {
            "precision_at_4": 0.0,
            "precision_at_8": 0.0,
            "n_profiles": 0,
            "note": "no labeled_set.json found — add one to enable precision eval",
        }

    examples = load_labeled_set(LABELED_PATH)
    profiles = _group_by_profile(examples)
    if not profiles:
        return {"precision_at_4": 0.0, "precision_at_8": 0.0, "n_profiles": 0}

    llm = LLMClient()

    p4_scores: list[float] = []
    p8_scores: list[float] = []

    for pe in profiles:
        # Build a throwaway ephemeral profile store + memory for this eval
        tmp_dir = EVAL_DIR / "_tmp" / pe.profile_id
        tmp_dir.mkdir(parents=True, exist_ok=True)
        store = ProfileStore(tmp_dir)
        memory = VectorMemory(tmp_dir)
        store.save_profile(
            Profile(
                description=pe.profile_description,
                categories=pe.categories,
                stated_interests=[],
            )
        )

        candidates = [
            Candidate(
                paper_id=ex.candidate_id,
                title=ex.candidate_title,
                abstract=ex.candidate_abstract,
                authors=[],
                categories=[],
                published="",
                url="",
            )
            for ex in pe.candidates
        ]
        relevant_ids = {ex.candidate_id for ex in pe.candidates if ex.is_relevant}
        scored = run_score(candidates, store, memory, llm)
        ranked_ids = [s.candidate.paper_id for s in scored]
        p4_scores.append(precision_at_k(ranked_ids, relevant_ids, 4))
        p8_scores.append(precision_at_k(ranked_ids, relevant_ids, 8))

    return {
        "precision_at_4": sum(p4_scores) / len(p4_scores),
        "precision_at_8": sum(p8_scores) / len(p8_scores),
        "n_profiles": len(profiles),
    }


def run_hallucination_eval() -> dict[str, Any]:
    """Evaluate hallucination rate on summaries from the labeled set.
    This assumes the labeled set has pre-generated summaries.
    """
    if not LABELED_PATH.exists():
        return {
            "mean_hallucination": 0.0,
            "n_summaries": 0,
            "worst": [],
        }
    with LABELED_PATH.open() as f:
        raw = json.load(f)

    rates: list[float] = []
    worst: list[dict[str, Any]] = []
    for ex in raw:
        summary = ex.get("generated_summary")
        if not summary:
            continue
        rate = hallucination_rate(summary, ex["candidate_abstract"])
        rates.append(rate)
        if rate > 0:
            from .metrics import extract_claims

            claims = extract_claims(summary)
            abstract_lower = ex["candidate_abstract"].lower()
            unsupported = [
                c for c in claims if c.lower() not in abstract_lower
            ]
            worst.append(
                {
                    "example_id": ex["example_id"],
                    "rate": rate,
                    "claims": unsupported[:5],
                }
            )
    worst.sort(key=lambda x: -x["rate"])
    return {
        "mean_hallucination": sum(rates) / len(rates) if rates else 0.0,
        "n_summaries": len(rates),
        "worst": worst,
    }


def run_grounded_eval() -> dict[str, Any]:
    """Evaluate grounded explanation accuracy."""
    if not GROUNDED_PATH.exists():
        return {
            "grounded_accuracy": 0.0,
            "n_rationales": 0,
            "failures": [],
        }
    with GROUNDED_PATH.open() as f:
        examples = json.load(f)

    correct = 0
    failures: list[dict[str, Any]] = []
    for ex in examples:
        is_correct, reason = grounded_explanation_accuracy(
            rationale=ex["generated_rationale"],
            prior_memory=ex["prior_memory"],
            expected_grounding=ex.get("expected_grounding"),
        )
        if is_correct:
            correct += 1
        else:
            failures.append({"example_id": ex["example_id"], "reason": reason})

    return {
        "grounded_accuracy": correct / len(examples) if examples else 0.0,
        "n_rationales": len(examples),
        "failures": failures,
    }


def main() -> None:
    print("Running precision eval...")
    prec = run_precision_eval()
    print(f"  precision@4 = {prec['precision_at_4']:.3f}")
    print(f"  precision@8 = {prec['precision_at_8']:.3f}")
    print(f"  n profiles  = {prec['n_profiles']}")

    print("Running hallucination eval...")
    hall = run_hallucination_eval()
    print(f"  mean hallucination rate = {hall['mean_hallucination']:.3f}")
    print(f"  n summaries             = {hall['n_summaries']}")

    print("Running grounded explanation eval...")
    grnd = run_grounded_eval()
    print(f"  grounded accuracy = {grnd['grounded_accuracy']:.3f}")
    print(f"  n rationales      = {grnd['n_rationales']}")

    results = {
        "timestamp": time.time(),
        "precision_at_4": prec["precision_at_4"],
        "precision_at_8": prec["precision_at_8"],
        "n_profiles": prec["n_profiles"],
        "mean_hallucination": hall["mean_hallucination"],
        "hallucination_worst": hall["worst"],
        "n_summaries": hall["n_summaries"],
        "grounded_accuracy": grnd["grounded_accuracy"],
        "n_rationales": grnd["n_rationales"],
        "grounded_failures": grnd["failures"],
    }

    report_md = render_report(results)
    REPORT_PATH.write_text(report_md)
    print(f"\nReport written to {REPORT_PATH}")

    # Append numeric-only row to history for regression tracking
    history_row = {
        k: v
        for k, v in results.items()
        if k
        in {
            "timestamp",
            "precision_at_4",
            "precision_at_8",
            "mean_hallucination",
            "grounded_accuracy",
            "n_profiles",
            "n_summaries",
            "n_rationales",
        }
    }
    with HISTORY_PATH.open("a") as f:
        f.write(json.dumps(history_row) + "\n")


if __name__ == "__main__":
    main()