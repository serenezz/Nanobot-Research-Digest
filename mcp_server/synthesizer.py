"""Digest synthesizer: turns scored candidates into a markdown digest where
each paper has a grounded "why this matters to you" rationale.

The rationale for each paper must either:
  (a) reference a specific prior paper from the user's memory, or
  (b) explicitly say "new direction for you" if no good prior match exists.

It must NEVER fabricate a prior paper, which is enforced at generation time by:
  1. Pre-retrieving the top-3 relevant prior papers from memory for each
     candidate *before* calling the LLM.
  2. Passing those prior papers in-context with ids and titles.
  3. Instructing the LLM it may only reference prior papers by the exact
     titles provided, and if none fit, it must say "new direction for you".
  4. Post-validating: after generation, check every rationale's cited
     title against the provided whitelist. Violations are rewritten.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .arxiv_client import Candidate
from .llm import LLMClient
from .memory import VectorMemory, PaperMemory
from .profile import Profile
from .scorer import ScoredCandidate


MAX_GROUNDING_CANDIDATES = 3
GROUNDING_MIN_SIMILARITY = 0.4


@dataclass
class Grounding:
    """Prior papers from memory that might ground a candidate's rationale."""

    candidate_id: str
    priors: list[tuple[PaperMemory, float]]  # (memory, similarity)

    def is_empty(self) -> bool:
        return not self.priors or self.priors[0][1] < GROUNDING_MIN_SIMILARITY

    def whitelist_titles(self) -> list[str]:
        return [p.title for p, _ in self.priors]


def _retrieve_groundings(
        scored: list[ScoredCandidate], memory: VectorMemory,
) -> dict[str, Grounding]:
    """For each candidate, pull the top-k most similar prior papers from memory."""
    out: dict[str, Grounding] = {}
    for sc in scored:
        if sc.embedding is None:
            out[sc.candidate.paper_id] = Grounding(sc.candidate.paper_id, [])
            continue
        priors = memory.search_by_vector(sc.embedding, k=MAX_GROUNDING_CANDIDATES)
        out[sc.candidate.paper_id] = Grounding(sc.candidate.paper_id, priors)
    return out


def _build_synthesis_prompt(
        profile: Profile, scored: list[ScoredCandidate], groundings: dict[str, Grounding],
) -> tuple[str, str]:
    system = (
        "You are writing a personalized weekly research digest for one specific "
        "ML practitioner. For each paper, write a 2-sentence factual summary "
        "followed by a one-sentence 'why this matters to YOU' rationale.\n\n"
        "CRITICAL RULES for the rationale:\n"
        "1. If the <priors> list for a paper is non-empty, you MAY reference "
        "   one of those prior papers by its EXACT title (use quotes). You "
        "   must not invent titles or authors.\n"
        "2. If the <priors> list is empty or the priors are not clearly "
        "   related, write: 'New direction for you — you haven't read in "
        "   this area yet.' Do NOT fabricate a connection.\n"
        "3. The rationale must be specific to THIS user. Generic statements "
        "   like 'this is important for the field' are forbidden.\n\n"
        "Output format: markdown with one section per paper, using the exact "
        "template shown in the user message. Do not add preamble or closing."
    )

    paper_blocks = []
    for i, sc in enumerate(scored, start=1):
        g = groundings[sc.candidate.paper_id]
        if g.is_empty():
            priors_text = "(none — mark as new direction)"
        else:
            priors_text = "\n".join(
                f'  - "{p.title}" (similarity {s:.2f})' for p, s in g.priors
            )
        paper_blocks.append(
            f"## Paper {i}\n"
            f"id: {sc.candidate.paper_id}\n"
            f"title: {sc.candidate.title}\n"
            f"authors: {', '.join(sc.candidate.authors[:4])}\n"
            f"abstract: {sc.candidate.abstract[:1000]}\n"
            f"<priors>\n{priors_text}\n</priors>"
        )
    papers_text = "\n\n---\n\n".join(paper_blocks)

    user = (
        "<user_profile>\n"
        f"{profile.description}\n"
        "</user_profile>\n\n"
        f"{papers_text}\n\n"
        "Produce the digest now using this exact template per paper:\n\n"
        "### {i}. {title}\n"
        "*{authors}* — [{paper_id}](https://arxiv.org/abs/{paper_id})\n\n"
        "{two-sentence summary}\n\n"
        "**Why this matters to you:** {grounded rationale}\n"
    )
    return system, user


_QUOTED_TITLE_RE = re.compile(r'"([^"]{5,})"')


def _validate_and_fix_rationales(
        markdown: str, groundings: dict[str, Grounding]
) -> tuple[str, dict[str, Any]]:
    """Check every quoted title in the output against the whitelist.

    Fabricated titles get replaced with the 'new direction' fallback line.
    Returns (fixed_markdown, validation_stats).
    """
    # Flatten whitelist
    whitelist: set[str] = set()
    for g in groundings.values():
        for t in g.whitelist_titles():
            whitelist.add(t.strip().lower())

    total_quotes = 0
    valid_quotes = 0
    fabricated: list[str] = []

    def _check(match: re.Match) -> str:
        nonlocal total_quotes, valid_quotes
        total_quotes += 1
        quoted = match.group(1).strip()
        if quoted.lower() in whitelist:
            valid_quotes += 1
            return match.group(0)
        fabricated.append(quoted)
        return f'[REMOVED fabricated reference: "{quoted}"]'

    fixed = _QUOTED_TITLE_RE.sub(_check, markdown)

    stats = {
        "total_quoted_titles": total_quotes,
        "valid_quoted_titles": valid_quotes,
        "fabricated_count": len(fabricated),
        "fabricated_titles": fabricated,
        "grounded_explanation_accuracy": (
            valid_quotes / total_quotes if total_quotes > 0 else 1.0
        ),
    }
    return fixed, stats


def generate_digest(
        profile: Profile, scored: list[ScoredCandidate], memory: VectorMemory, llm: LLMClient,
) -> dict[str, Any]:
    """Build the full digest markdown and return it with validation stats."""
    if not scored:
        return {
            "digest_markdown": "_No relevant papers this week._",
            "validation": {},
            "uncertain_paper_ids": [],
        }

    groundings = _retrieve_groundings(scored, memory)
    system, user = _build_synthesis_prompt(profile, scored, groundings)
    response = llm.strong(system, user, max_tokens=4096, temperature=0.3)
    fixed_md, stats = _validate_and_fix_rationales(response.text, groundings)

    # Wrap with a header
    header = (
        "# Your Research Digest\n\n"
        f"*Personalized for: {profile.description[:120]}*\n\n"
        f"{len(scored)} papers, selected from this week's arXiv feed.\n\n"
        "---\n\n"
    )

    uncertain_ids = [sc.candidate.paper_id for sc in scored if sc.uncertain]
    footer_parts = ["\n\n---\n"]
    if uncertain_ids:
        footer_parts.append(
            f"\n*I was uncertain about {len(uncertain_ids)} of these — "
            "if you get a chance, let me know which were useful.*\n"
        )

    return {
        "digest_markdown": header + fixed_md + "".join(footer_parts),
        "validation": stats,
        "uncertain_paper_ids": uncertain_ids,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
    }