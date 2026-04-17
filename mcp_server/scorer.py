"""Relevance scoring for candidate papers.

Two-stage hybrid:

  Stage 1 (cheap): Embedding similarity between each candidate and the user's
  weighted interest vector (from decayed rating history). Ranks fast.

  Stage 2 (LLM, batched): The fast model re-ranks the top N from stage 1 with
  access to the user's natural-language profile. Returns a calibrated 0-1 score
  and a short reasoning string per paper.

Uncertainty: papers whose stage-2 scores fall in [0.4, 0.6] are flagged as
uncertain. These are the papers the agent will ask the user to rate — active
learning on the decision boundary, not the whole digest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np

from .arxiv_client import Candidate
from .llm import LLMClient
from .memory import VectorMemory
from .profile import (
    Profile,
    ProfileStore,
    RATING_HALF_LIFE_DAYS,
    CLICK_HALF_LIFE_DAYS,
    compute_interest_vector,
)


UNCERTAIN_LOW = 0.4
UNCERTAIN_HIGH = 0.6
STAGE1_KEEP = 20  # how many candidates survive embedding filter


@dataclass
class ScoredCandidate:
    candidate: Candidate
    score: float  # 0-1 from stage 2
    embedding_similarity: float  # 0-1 from stage 1
    reasoning: str
    uncertain: bool
    # A handle the synthesizer will use to retrieve this paper's embedding
    embedding: np.ndarray | None = field(default=None, repr=False)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.candidate.paper_id,
            "title": self.candidate.title,
            "score": round(self.score, 3),
            "embedding_similarity": round(self.embedding_similarity, 3),
            "reasoning": self.reasoning,
            "uncertain": self.uncertain,
        }


def _build_interest_vector(
    profile_store: ProfileStore, memory: VectorMemory
) -> np.ndarray | None:
    """Weighted interest vector from decayed rating + click history."""
    ratings = profile_store.load_ratings()
    clicks = profile_store.load_clicks()

    events_and_embeds: list[tuple[float, np.ndarray]] = []

    for r in ratings:
        if r.rating <= 0:
            # Negative ratings don't contribute to the interest centroid
            continue
        emb = memory.get_embedding(r.paper_id)
        if emb is not None:
            events_and_embeds.append((r.decayed_weight(RATING_HALF_LIFE_DAYS), emb))

    for c in clicks:
        emb = memory.get_embedding(c.paper_id)
        if emb is not None:
            # Clicks get half the weight of an equivalent-age positive rating
            w = 0.5 * c.decayed_weight(CLICK_HALF_LIFE_DAYS)
            events_and_embeds.append((w, emb))

    return compute_interest_vector(events_and_embeds)


def _stage1_embedding_filter(
    candidates: list[Candidate], interest_vector: np.ndarray | None, 
    memory: VectorMemory, keep: int = STAGE1_KEEP,
) -> list[tuple[Candidate, float, np.ndarray]]:
    """Embed candidates and rank by similarity to the interest vector."""
    if not candidates:
        return []
    texts = [f"{c.title}\n\n{c.abstract}" for c in candidates]
    embeddings = memory.embed_batch(texts)  # (n, d), normalized

    if interest_vector is None:
        # Cold start with no history
        return [(c, 0.5, e) for c, e in zip(candidates, embeddings)][:keep]

    sims = embeddings @ interest_vector  # cosine similarities
    order = np.argsort(-sims)[:keep]
    return [(candidates[i], float(sims[i]), embeddings[i]) for i in order]


def _stage2_llm_rerank(
    profile: Profile, top: list[tuple[Candidate, float, np.ndarray]], llm: LLMClient,
) -> list[ScoredCandidate]:
    """Batched LLM rerank. One call scores all top-20 candidates."""
    if not top:
        return []

    candidate_blobs = []
    for i, (c, sim, _) in enumerate(top):
        candidate_blobs.append(
            f"[{i}] id={c.paper_id}\n"
            f"title: {c.title}\n"
            f"categories: {', '.join(c.categories)}\n"
            f"abstract: {c.abstract[:800]}"
        )
    candidates_text = "\n\n---\n\n".join(candidate_blobs)

    system = (
        "You are a relevance scorer for a personalized research digest. "
        "Score each candidate paper from 0.0 to 1.0 for how relevant it is "
        "to the given user profile. Return ONLY a JSON object with key "
        '"scores" mapping to a list of objects with fields '
        '"index" (int), "score" (float 0-1), and "reasoning" (one sentence). '
        "Calibration: 0.0-0.3 = not relevant, 0.4-0.6 = uncertain/edge case, "
        "0.7-1.0 = clearly relevant. Use the full range; do not cluster scores."
    )

    user = (
        "<user_profile>\n"
        f"{profile.description}\n\n"
        f"Stated interests: {', '.join(profile.stated_interests) or '(none)'}\n"
        f"Tracked categories: {', '.join(profile.categories)}\n"
        "</user_profile>\n\n"
        "<candidates>\n"
        f"{candidates_text}\n"
        "</candidates>\n\n"
        "Return JSON now."
    )

    data = llm.fast_json(system, user, max_tokens=3000)

    scores_by_index: dict[int, tuple[float, str]] = {}
    for item in data.get("scores", []):
        try:
            scores_by_index[int(item["index"])] = (
                float(item["score"]),
                str(item.get("reasoning", ""))[:300],
            )
        except (KeyError, ValueError, TypeError):
            continue

    scored: list[ScoredCandidate] = []
    for i, (c, sim, emb) in enumerate(top):
        score, reasoning = scores_by_index.get(i, (sim, "fallback to embedding sim"))
        uncertain = UNCERTAIN_LOW <= score <= UNCERTAIN_HIGH
        scored.append(
            ScoredCandidate(
                candidate=c,
                score=score,
                embedding_similarity=sim,
                reasoning=reasoning,
                uncertain=uncertain,
                embedding=emb,
            )
        )
    scored.sort(key=lambda s: s.score, reverse=True)
    return scored


def score_candidates(
    candidates: list[Candidate], profile_store: ProfileStore, memory: VectorMemory,
    llm: LLMClient) -> list[ScoredCandidate]:
    """Public entry point: two-stage score on a list of candidates."""
    profile = profile_store.load_profile()
    if profile is None:
        raise RuntimeError("No profile found. Run onboarding first.")

    interest_vector = _build_interest_vector(profile_store, memory)
    stage1 = _stage1_embedding_filter(candidates, interest_vector, memory)
    stage2 = _stage2_llm_rerank(profile, stage1, llm)
    return stage2