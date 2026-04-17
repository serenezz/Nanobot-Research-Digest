"""arXiv API wrapper for fetching recent papers in tracked categories.

Thin wrapper around the `arxiv` package:
  1. Fetch papers published in the last N days in given categories
  2. Fetch a specific paper by id (for onboarding)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import arxiv


@dataclass
class Candidate:
    """A paper candidate fetched from arXiv."""

    paper_id: str  # Short id
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    published: str  # ISO datetime
    url: str


def _result_to_candidate(r: arxiv.Result) -> Candidate:
    # arxiv package returns the full URL as entry_id
    short_id = r.entry_id.rsplit("/", 1)[-1]
    # Strip version suffix
    if "v" in short_id:
        short_id = short_id.rsplit("v", 1)[0]
    return Candidate(
        paper_id=short_id,
        title=r.title.strip().replace("\n", " "),
        abstract=r.summary.strip().replace("\n", " "),
        authors=[a.name for a in r.authors],
        categories=list(r.categories),
        published=r.published.isoformat(),
        url=r.entry_id,
    )


def fetch_recent(
        categories: list[str], days: int = 7, max_results: int = 100,
) -> list[Candidate]:
    """Fetch papers published in the within days in any of the categories."""
    if not categories:
        return []
    cat_query = " OR ".join(f"cat:{c}" for c in categories)
    search = arxiv.Search(
        query=cat_query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    client = arxiv.Client(page_size=50, delay_seconds=3.0, num_retries=3)
    out: list[Candidate] = []
    for r in client.results(search):
        if r.published < cutoff:
            break
        out.append(_result_to_candidate(r))
    return out


def fetch_by_id(paper_id: str) -> Candidate | None:
    search = arxiv.Search(id_list=[paper_id])
    client = arxiv.Client(delay_seconds=3.0, num_retries=3)
    for r in client.results(search):
        return _result_to_candidate(r)
    return None


def fetch_many_by_id(paper_ids: list[str]) -> list[Candidate]:
    if not paper_ids:
        return []
    search = arxiv.Search(id_list=paper_ids)
    client = arxiv.Client(page_size=50, delay_seconds=3.0, num_retries=3)
    return [_result_to_candidate(r) for r in client.results(search)]