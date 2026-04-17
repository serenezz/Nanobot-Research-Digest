"""User profile: stated interests, rating history, and drift detection.

Two layers of data:
  - profile.json — structured interests + natural-language profile + metadata
  - ratings.jsonl — append-only rating log (source of truth for history)
  - clicks.jsonl — append-only click-through log (primary behavioral signal)

Exponential decay applies to both ratings and clicks when computing the
current interest vector, papers engaged with long ago count less than recent ones.

Drift detection runs on demand: if recent engagement embeddings diverge from
the long-term profile embedding beyond a threshold for 2+ weeks, it is flagged 
drift and let the agent ask the user.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import numpy as np


# A rating from 60 days ago has half the weight of today's
RATING_HALF_LIFE_DAYS = 60.0
CLICK_HALF_LIFE_DAYS = 30.0

# Cosine distance between recent activity centroid and profile centroid
DRIFT_COSINE_THRESHOLD = 0.35
DRIFT_MIN_RECENT_EVENTS = 5
DRIFT_WINDOW_DAYS = 21


@dataclass
class Profile:
    """Structured user profile. Serialized to profile.json."""

    # Natural-language description shown to the user and edited by them
    description: str = ""

    # arxiv categories to track
    categories: list[str] = field(default_factory=list)

    # User-stated interests as free-text keywords
    stated_interests: list[str] = field(default_factory=list)

    # Unix timestamp of profile creation
    created_at: float = field(default_factory=time.time)
    # Unix timestamp of last profile update
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Profile":
        return cls(**d)


@dataclass
class RatingEvent:
    paper_id: str  # arxiv id
    rating: int  # +1 or -1
    timestamp: float
    context: str = ""  # optional note from user

    def age_days(self, now: float | None = None) -> float:
        now = now or time.time()
        return (now - self.timestamp) / 86400.0

    def decayed_weight(self, half_life_days: float, now: float | None = None) -> float:
        age = self.age_days(now)
        return math.pow(0.5, age / half_life_days)


@dataclass
class ClickEvent:
    paper_id: str
    timestamp: float
    # Did the user actually open the paper (strong signal) or just hover (weak)
    strength: float = 1.0

    def age_days(self, now: float | None = None) -> float:
        now = now or time.time()
        return (now - self.timestamp) / 86400.0

    def decayed_weight(self, half_life_days: float, now: float | None = None) -> float:
        return self.strength * math.pow(0.5, self.age_days(now) / half_life_days)


class ProfileStore:
    """On-disk profile + rating + click storage."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.profile_path = self.data_dir / "profile.json"
        self.ratings_path = self.data_dir / "ratings.jsonl"
        self.clicks_path = self.data_dir / "clicks.jsonl"

    # === Profile ===

    def profile_exists(self) -> bool:
        return self.profile_path.exists()

    def load_profile(self) -> Profile | None:
        if not self.profile_path.exists():
            return None
        with self.profile_path.open() as f:
            return Profile.from_dict(json.load(f))

    def save_profile(self, profile: Profile) -> None:
        profile.updated_at = time.time()
        with self.profile_path.open("w") as f:
            json.dump(profile.to_dict(), f, indent=2)

    # === Ratings ===

    def append_rating(self, event: RatingEvent) -> None:
        with self.ratings_path.open("a") as f:
            f.write(json.dumps(asdict(event)) + "\n")

    def load_ratings(self) -> list[RatingEvent]:
        if not self.ratings_path.exists():
            return []
        events = []
        with self.ratings_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(RatingEvent(**json.loads(line)))
        return events

    # === Clicks ===

    def append_click(self, event: ClickEvent) -> None:
        with self.clicks_path.open("a") as f:
            f.write(json.dumps(asdict(event)) + "\n")

    def load_clicks(self) -> list[ClickEvent]:
        if not self.clicks_path.exists():
            return []
        events = []
        with self.clicks_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(ClickEvent(**json.loads(line)))
        return events


def compute_interest_vector(
    events_and_embeddings: list[tuple[float, np.ndarray]],
) -> np.ndarray | None:
    """Weighted average of embeddings, where weights are already decayed."""
    if not events_and_embeddings:
        return None
    weights = np.array([w for w, _ in events_and_embeddings])
    embeddings = np.stack([e for _, e in events_and_embeddings])
    if weights.sum() == 0:
        return None
    weighted = (embeddings.T * weights).T.sum(axis=0) / weights.sum()
    # Normalize
    norm = np.linalg.norm(weighted)
    if norm == 0:
        return None
    return weighted / norm


def detect_drift(
    long_term_vector: np.ndarray | None, recent_vector: np.ndarray | None, n_recent_events: int,
) -> dict[str, Any]:
    """Check whether recent engagement diverges from long-term profile.

    Returns a dict with:
      - drift_detected: bool
      - reason: human-readable explanation
      - cosine_distance: float or None
    """
    if long_term_vector is None or recent_vector is None:
        return {
            "drift_detected": False,
            "reason": "not enough history to assess drift",
            "cosine_distance": None,
        }
    if n_recent_events < DRIFT_MIN_RECENT_EVENTS:
        return {
            "drift_detected": False,
            "reason": f"only {n_recent_events} recent events (need {DRIFT_MIN_RECENT_EVENTS})",
            "cosine_distance": None,
        }
    cos_sim = float(np.dot(long_term_vector, recent_vector))
    cos_dist = 1.0 - cos_sim
    drift = cos_dist > DRIFT_COSINE_THRESHOLD
    return {
        "drift_detected": drift,
        "reason": (
            f"recent activity cosine distance {cos_dist:.2f} "
            f"{'exceeds' if drift else 'within'} threshold {DRIFT_COSINE_THRESHOLD}"
        ),
        "cosine_distance": cos_dist,
    }