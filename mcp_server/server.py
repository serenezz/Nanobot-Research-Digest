"""MCP server entry point.

Exposes the research-digest tools to nanobot via the Model Context Protocol.
Also supports onboard as a CLI subcommand for the initial paper-paste flow,
since onboarding is a one-shot action the user runs before the agent loop.

Run modes:
  python -m mcp_server.server serve
      Start the MCP server on stdio. This is what nanobot's mcpServers config
      will invoke.
  python -m mcp_server.server onboard --papers 2401.12345 2402.67890 ...
      Run onboarding: fetch the given papers, embed them, generate an initial
      natural-language profile, and save it. Interactive.

The MCP tool surface the agent sees:
  get_profile() -> profile dict or null
  onboard_from_papers(paper_ids: list[str]) -> profile
  check_drift() -> drift report
  fetch_candidates(days: int = 7) -> list[candidate]
  score_candidates(candidates: list[candidate]) -> list[scored_candidate]
  generate_digest(scored: list[scored_candidate]) -> digest markdown + stats
  record_rating(paper_id: str, rating: int, context: str = "") -> ack
  record_clickthrough(paper_id: str) -> ack
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np

from . import arxiv_client
from .llm import LLMClient
from .memory import VectorMemory, PaperMemory
from .profile import (
    ClickEvent, Profile, ProfileStore, RatingEvent, RATING_HALF_LIFE_DAYS,
    CLICK_HALF_LIFE_DAYS, DRIFT_WINDOW_DAYS, compute_interest_vector, detect_drift,
)
from .scorer import ScoredCandidate, score_candidates as run_score
from .synthesizer import generate_digest as run_generate_digest


DATA_DIR = Path("./data")


# === Shared state ===

class ServerState:
    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.profile_store = ProfileStore(data_dir)
        self.memory = VectorMemory(data_dir)
        self.llm = LLMClient()


# === Onboarding ===

def _infer_profile_description(papers: list[arxiv_client.Candidate], llm: LLMClient
) -> tuple[str, list[str], list[str]]:
    """Ask the LLM to summarize the user's interests from their seed papers."""
    papers_text = "\n\n".join(
        f"[{p.paper_id}] {p.title}\nCategories: {', '.join(p.categories)}\n"
        f"Abstract: {p.abstract[:500]}"
        for p in papers
    )
    system = (
        "You are inferring a research interest profile for an ML practitioner "
        "from papers they said they read and cared about. Return ONLY a JSON "
        "object with fields:\n"
        '  "description": 2-3 sentence natural-language description of their '
        "interests, written in second person ('You seem to care about...'). "
        "Be specific about subfields and techniques, not generic.\n"
        '  "stated_interests": list of 5-10 short keyword phrases.\n'
        '  "categories": list of arxiv category codes (e.g. "cs.CL", "cs.LG") '
        "covering these interests."
    )
    user = f"<seed_papers>\n{papers_text}\n</seed_papers>\n\nReturn JSON now."
    data = llm.fast_json(system, user, max_tokens=1024)
    return (
        str(data.get("description", "")),
        list(data.get("stated_interests", [])),
        list(data.get("categories", [])),
    )


def onboard_from_papers(paper_ids: list[str], state: ServerState) -> dict[str, Any]:
    """Run the onboarding flow: fetch papers, embed, infer profile, save."""
    if not paper_ids:
        return {"ok": False, "error": "no paper ids provided"}

    fetched = arxiv_client.fetch_many_by_id(paper_ids)
    if not fetched:
        return {"ok": False, "error": "no papers could be fetched"}

    # Add to memory as seed history
    now = time.time()
    memories = [
        PaperMemory(
            paper_id=p.paper_id,
            title=p.title,
            abstract=p.abstract,
            categories=p.categories,
            published=p.published,
            rating=1,
            added_at=now,
        )
        for p in fetched
    ]
    state.memory.add_batch(memories)

    for p in fetched:
        state.profile_store.append_rating(
            RatingEvent(
                paper_id=p.paper_id,
                rating=1,
                timestamp=now,
                context="onboarding seed",
            )
        )

    # Infer natural-language profile from the seed papers
    description, stated, categories = _infer_profile_description(fetched, state.llm)
    profile = Profile(
        description=description,
        categories=categories,
        stated_interests=stated,
        created_at=now,
        updated_at=now,
    )
    state.profile_store.save_profile(profile)

    return {
        "ok": True,
        "profile": profile.to_dict(),
        "seed_papers": [{"id": p.paper_id, "title": p.title} for p in fetched],
        "message": (
            "Onboarding complete. Your first digest will be a calibration "
            "digest — rate freely, next week's will be noticeably better."
        ),
    }


# === Tool implementations ===

def tool_get_profile(state: ServerState) -> dict[str, Any]:
    profile = state.profile_store.load_profile()
    if profile is None:
        return {"exists": False}
    return {"exists": True, "profile": profile.to_dict()}


def tool_check_drift(state: ServerState) -> dict[str, Any]:
    profile = state.profile_store.load_profile()
    if profile is None:
        return {"drift_detected": False, "reason": "no profile"}

    ratings = state.profile_store.load_ratings()
    clicks = state.profile_store.load_clicks()
    now = time.time()
    window_cutoff = now - DRIFT_WINDOW_DAYS * 86400.0

    # Long-term
    long_term_events: list[tuple[float, np.ndarray]] = []
    for r in ratings:
        if r.rating <= 0:
            continue
        emb = state.memory.get_embedding(r.paper_id)
        if emb is not None:
            long_term_events.append(
                (r.decayed_weight(RATING_HALF_LIFE_DAYS, now), emb)
            )
    for c in clicks:
        emb = state.memory.get_embedding(c.paper_id)
        if emb is not None:
            long_term_events.append(
                (0.5 * c.decayed_weight(CLICK_HALF_LIFE_DAYS, now), emb)
            )

    # Recent
    recent_events: list[tuple[float, np.ndarray]] = []
    for r in ratings:
        if r.timestamp < window_cutoff or r.rating <= 0:
            continue
        emb = state.memory.get_embedding(r.paper_id)
        if emb is not None:
            recent_events.append((1.0, emb))
    for c in clicks:
        if c.timestamp < window_cutoff:
            continue
        emb = state.memory.get_embedding(c.paper_id)
        if emb is not None:
            recent_events.append((0.5, emb))

    long_term_vec = compute_interest_vector(long_term_events)
    recent_vec = compute_interest_vector(recent_events)
    report = detect_drift(long_term_vec, recent_vec, len(recent_events))

    if report["drift_detected"]:
        report["check_in_message"] = (
            "I've noticed your recent reading is drifting from your stored "
            "profile. Have your interests shifted? If so, describe where you "
            "want to focus now and I'll update the profile."
        )
    return report


def tool_fetch_candidates(state: ServerState, days: int = 7) -> dict[str, Any]:
    profile = state.profile_store.load_profile()
    if profile is None:
        return {"ok": False, "error": "no profile — run onboarding first"}
    candidates = arxiv_client.fetch_recent(profile.categories, days=days)
    return {
        "ok": True,
        "count": len(candidates),
        "candidates": [
            {
                "paper_id": c.paper_id,
                "title": c.title,
                "abstract": c.abstract,
                "authors": c.authors,
                "categories": c.categories,
                "published": c.published,
                "url": c.url,
            }
            for c in candidates
        ],
    }


def tool_score_candidates(
        state: ServerState, candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    cand_objs = [
        arxiv_client.Candidate(
            paper_id=c["paper_id"],
            title=c["title"],
            abstract=c["abstract"],
            authors=c.get("authors", []),
            categories=c.get("categories", []),
            published=c.get("published", ""),
            url=c.get("url", ""),
        )
        for c in candidates
    ]
    scored = run_score(cand_objs, state.profile_store, state.memory, state.llm)
    # Keep scored candidates' embeddings in a server-side cache
    state._last_scored = scored
    return {
        "ok": True,
        "scored": [s.to_public_dict() for s in scored],
    }


def tool_generate_digest(state: ServerState, top_k: int = 8) -> dict[str, Any]:
    profile = state.profile_store.load_profile()
    if profile is None:
        return {"ok": False, "error": "no profile"}

    scored: list[ScoredCandidate] = getattr(state, "_last_scored", [])
    if not scored:
        return {"ok": False, "error": "must call score_candidates first"}

    top = scored[:top_k]
    result = run_generate_digest(profile, top, state.memory, state.llm)
    digest_path = state.data_dir / "digest.md"
    digest_path.write_text(result["digest_markdown"])
    result["digest_path"] = str(digest_path)

    # Generate HTML digest with click-tracking links
    from .html_digest import digest_markdown_to_html, generate_click_server_script

    paper_ids = [sc.candidate.paper_id for sc in top]
    html_content = digest_markdown_to_html(
        result["digest_markdown"], paper_ids, state.data_dir
    )
    html_path = state.data_dir / "digest.html"
    html_path.write_text(html_content)
    result["digest_html_path"] = str(html_path)

    # Write the click-tracking server script
    server_script = generate_click_server_script(state.data_dir)
    server_path = state.data_dir / "click_server.py"
    server_path.write_text(server_script)

    return {"ok": True, **result}


def tool_record_rating(
state: ServerState, paper_id: str, rating: int, context: str = ""
) -> dict[str, Any]:
    if rating not in (-1, 0, 1):
        return {"ok": False, "error": "rating must be -1, 0, or 1"}

    # Make sure this paper exists in memory so the embedding is available
    if state.memory.get(paper_id) is None:
        fetched = arxiv_client.fetch_by_id(paper_id)
        if fetched is not None:
            state.memory.add(
                PaperMemory(
                    paper_id=fetched.paper_id,
                    title=fetched.title,
                    abstract=fetched.abstract,
                    categories=fetched.categories,
                    published=fetched.published,
                    rating=rating,
                    added_at=time.time(),
                )
            )

    state.profile_store.append_rating(
        RatingEvent(
            paper_id=paper_id,
            rating=rating,
            timestamp=time.time(),
            context=context,
        )
    )
    visible_change = (
        "Noted as relevant — I'll surface more like this."
        if rating > 0
        else (
            "Noted as not relevant — I'll downweight similar work."
            if rating < 0
            else "Acknowledged."
        )
    )
    return {"ok": True, "visible_change": visible_change}


def tool_record_clickthrough(state: ServerState, paper_id: str) -> dict[str, Any]:
    if state.memory.get(paper_id) is None:
        fetched = arxiv_client.fetch_by_id(paper_id)
        if fetched is not None:
            state.memory.add(
                PaperMemory(
                    paper_id=fetched.paper_id,
                    title=fetched.title,
                    abstract=fetched.abstract,
                    categories=fetched.categories,
                    published=fetched.published,
                    rating=0,
                    added_at=time.time(),
                )
            )
    state.profile_store.append_click(
        ClickEvent(paper_id=paper_id, timestamp=time.time(), strength=1.0)
    )
    return {"ok": True}


# === MCP server plumbing ===


async def run_mcp_server() -> None:
    """Expose the tools above over MCP stdio transport."""
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import TextContent, Tool

    state = ServerState()
    server = Server("research-digest")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name="get_profile",
                description="Return the current user profile, or null if not onboarded.",
                inputSchema={"type": "object", "properties": {}},
            ),
            Tool(
                name="onboard_from_papers",
                description=(
                    "Onboard the user from a list of arXiv paper IDs they have read "
                    "and cared about. Seeds memory and infers a natural-language profile."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "paper_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        }
                    },
                    "required": ["paper_ids"],
                },
            ),
            Tool(
                name="check_drift",
                description=(
                    "Check whether the user's recent engagement diverges from the "
                    "long-term profile. If drift is detected, returns a check-in "
                    "message the agent should surface to the user."
                ),
                inputSchema={"type": "object", "properties": {}},
            ),
            Tool(
                name="fetch_candidates",
                description=(
                    "Fetch recent arXiv papers in the user's tracked categories."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "days": {"type": "integer", "default": 7},
                    },
                },
            ),
            Tool(
                name="score_candidates",
                description=(
                    "Score candidate papers for personalized relevance. Returns "
                    "scored candidates sorted by score, with uncertainty flags."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "candidates": {"type": "array", "items": {"type": "object"}}
                    },
                    "required": ["candidates"],
                },
            ),
            Tool(
                name="generate_digest",
                description=(
                    "Generate the markdown digest from the last-scored candidates. "
                    "Must be called after score_candidates. Produces grounded "
                    "rationales that cite the user's prior papers from memory."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {"top_k": {"type": "integer", "default": 8}},
                },
            ),
            Tool(
                name="record_rating",
                description="Record a user rating (+1, -1) for a paper.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "paper_id": {"type": "string"},
                        "rating": {"type": "integer"},
                        "context": {"type": "string"},
                    },
                    "required": ["paper_id", "rating"],
                },
            ),
            Tool(
                name="record_clickthrough",
                description="Record that the user clicked through to read a paper.",
                inputSchema={
                    "type": "object",
                    "properties": {"paper_id": {"type": "string"}},
                    "required": ["paper_id"],
                },
            ),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        try:
            if name == "get_profile":
                result = tool_get_profile(state)
            elif name == "onboard_from_papers":
                result = onboard_from_papers(arguments["paper_ids"], state)
            elif name == "check_drift":
                result = tool_check_drift(state)
            elif name == "fetch_candidates":
                result = tool_fetch_candidates(
                    state, days=arguments.get("days", 7)
                )
            elif name == "score_candidates":
                result = tool_score_candidates(state, arguments["candidates"])
            elif name == "generate_digest":
                result = tool_generate_digest(
                    state, top_k=arguments.get("top_k", 8)
                )
            elif name == "record_rating":
                result = tool_record_rating(
                    state,
                    paper_id=arguments["paper_id"],
                    rating=arguments["rating"],
                    context=arguments.get("context", ""),
                )
            elif name == "record_clickthrough":
                result = tool_record_clickthrough(state, arguments["paper_id"])
            else:
                result = {"ok": False, "error": f"unknown tool: {name}"}
        except Exception as e:
            result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return [TextContent(type="text", text=json.dumps(result, default=str))]

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


# === CLI ===

def _cli() -> None:
    parser = argparse.ArgumentParser(description="Research Digest MCP server")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("serve", help="Run as MCP stdio server")

    p_onboard = sub.add_parser("onboard", help="Run initial onboarding")
    p_onboard.add_argument(
        "--papers",
        nargs="+",
        required=True,
        help="arXiv paper IDs you've read and cared about",
    )

    args = parser.parse_args()

    if args.cmd == "serve":
        asyncio.run(run_mcp_server())
    elif args.cmd == "onboard":
        state = ServerState()
        result = onboard_from_papers(args.papers, state)
        print(json.dumps(result, indent=2, default=str))
        sys.exit(0 if result.get("ok") else 1)


if __name__ == "__main__":
    _cli()