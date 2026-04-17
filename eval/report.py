"""Render eval results to a markdown report."""

from __future__ import annotations

from datetime import datetime
from typing import Any


def render_report(results: dict[str, Any]) -> str:
    lines = [
        "# Research Digest — Evaluation Report",
        "",
        f"_Generated: {datetime.now().isoformat(timespec='seconds')}_",
        "",
        "## Headline metrics",
        "",
        "| Metric | Value | N |",
        "|---|---|---|",
        f"| precision@8 | **{results['precision_at_8']:.3f}** | {results['n_profiles']} |",
        f"| precision@4 | {results['precision_at_4']:.3f} | {results['n_profiles']} |",
        f"| Hallucination rate (mean) | **{results['mean_hallucination']:.3f}** | {results['n_summaries']} |",
        f"| Grounded explanation accuracy | **{results['grounded_accuracy']:.3f}** | {results['n_rationales']} |",
        "",
        "## Notes",
        "",
        "- **precision@k** is computed by treating each labeled profile as a "
        "query and scoring its candidate pool end-to-end through the real "
        "scorer (embedding filter + LLM rerank).",
        "- **Hallucination rate** is a lightweight proper-noun + numeric-claim "
        "check against the source abstract. It under-reports vs. NLI-based "
        "checks, but false positives are rare — a non-zero score is always "
        "a real problem.",
        "- **Grounded explanation accuracy** is measured on a separate set "
        "where each example has a simulated prior-memory and a ground-truth "
        "grounding (either a specific prior paper id, or None meaning the "
        "correct answer is 'new direction for you').",
        "",
    ]

    if results.get("grounded_failures"):
        lines.append("## Grounded explanation failures")
        lines.append("")
        for f in results["grounded_failures"][:10]:
            lines.append(f"- `{f['example_id']}`: {f['reason']}")
        lines.append("")

    if results.get("hallucination_worst"):
        lines.append("## Worst hallucinations")
        lines.append("")
        for h in results["hallucination_worst"][:5]:
            lines.append(
                f"- `{h['example_id']}` (rate {h['rate']:.2f}): "
                f"unsupported claims: {h['claims']}"
            )
        lines.append("")

    return "\n".join(lines)