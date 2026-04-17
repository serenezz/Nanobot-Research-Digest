#!/usr/bin/env python3
"""Standalone runner — executes the full digest pipeline from the command line.

Calls the same tool functions as the MCP server, just sequentially instead
of through nanobot's LLM-driven loop.

Usage:

  # Step 1: Onboard (first time only)
  python run.py onboard 2408.11049 2502.10424 2504.11320

  # Step 2: Generate a digest (ratings for uncertain papers are asked inline)
  python run.py digest

  # Step 3: Start the click tracker, then open the digest in a browser
  python data/click_server.py &
  open data/digest.html

  # Step 4: Run the evaluation harness
  python run.py eval

Other commands:

  python run.py profile         View current profile
  python run.py edit-profile    Edit profile interactively
  python run.py drift           Check for interest drift
  python run.py rate <id> +1    Manually rate a paper (optional)
  python run.py click <id>      Manually log a click (fallback if not using HTML)
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from mcp_server.server import (
    ServerState,
    onboard_from_papers,
    tool_check_drift,
    tool_fetch_candidates,
    tool_generate_digest,
    tool_get_profile,
    tool_record_clickthrough,
    tool_record_rating,
    tool_score_candidates,
)


DATA_DIR = PROJECT_ROOT / "data"


def _state() -> ServerState:
    return ServerState(data_dir=DATA_DIR)


# === Commands ===

def cmd_onboard(paper_ids: list[str]) -> None:
    """Onboard from pasted arXiv paper IDs."""
    print(f"Onboarding from {len(paper_ids)} papers...")
    print(f"  IDs: {', '.join(paper_ids)}")
    print()

    state = _state()
    result = onboard_from_papers(paper_ids, state)

    if not result.get("ok"):
        print(f"ERROR: {result.get('error')}")
        sys.exit(1)

    print("Profile inferred from your papers:")
    print("-" * 60)
    print(result["profile"]["description"])
    print("-" * 60)
    print()
    print(f"Categories: {', '.join(result['profile']['categories'])}")
    print(f"Interests:  {', '.join(result['profile']['stated_interests'])}")
    print()
    print("Seed papers loaded:")
    for p in result["seed_papers"]:
        print(f"  [{p['id']}] {p['title']}")
    print()
    print(result["message"])
    print()
    print("Next step: run `python run.py digest` to generate your first digest.")


def cmd_digest(days: int = 7) -> None:
    """Run the full digest pipeline: fetch → score → synthesize."""
    state = _state()

    # 1. Check profile
    prof = tool_get_profile(state)
    if not prof["exists"]:
        print("No profile found. Run `python run.py onboard ...` first.")
        sys.exit(1)
    print(f"Profile: {prof['profile']['description'][:100]}...")
    print()

    # 2. Check drift
    print("Checking for interest drift...")
    drift = tool_check_drift(state)
    if drift.get("drift_detected"):
        print()
        print("DRIFT DETECTED")
        print(drift.get("check_in_message", ""))
        print()
        answer = input("Update profile? (y/n, or type new description): ").strip()
        if answer.lower() == "y":
            print("Run `python run.py edit-profile` to update, then re-run digest.")
            return
        elif answer.lower() != "n" and len(answer) > 10:
            # They typed a new description
            profile = state.profile_store.load_profile()
            if profile:
                profile.description = answer
                state.profile_store.save_profile(profile)
                print("Profile updated.")
    else:
        print(f"  No drift. ({drift.get('reason', '')})")
    print()

    # 3. Fetch candidates
    print(f"Fetching papers from the last {days} days...")
    fetch_result = tool_fetch_candidates(state, days=days)
    if not fetch_result.get("ok"):
        print(f"ERROR: {fetch_result.get('error')}")
        sys.exit(1)
    n = fetch_result["count"]
    print(f"  Found {n} candidate papers.")
    if n == 0:
        print("No new papers. Try increasing the day window: python run.py digest --days 14")
        return
    print()

    # 4. Score candidates
    print(f"Scoring {n} candidates (embedding filter → LLM rerank)...")
    score_result = tool_score_candidates(state, fetch_result["candidates"])
    if not score_result.get("ok"):
        print(f"ERROR: {score_result.get('error')}")
        sys.exit(1)

    scored = score_result["scored"]
    print(f"  Top 8 scores: {[s['score'] for s in scored[:8]]}")
    uncertain = [s for s in scored[:8] if s["uncertain"]]
    if uncertain:
        print(f"  Uncertain papers (will ask you to rate): {len(uncertain)}")
    print()

    # 5. Generate digest
    print("Generating digest with grounded rationales...")
    digest_result = tool_generate_digest(state, top_k=8)
    if not digest_result.get("ok"):
        print(f"ERROR: {digest_result.get('error')}")
        sys.exit(1)

    digest_path = digest_result.get("digest_path", DATA_DIR / "digest.md")
    print(f"  Written to: {digest_path}")

    validation = digest_result.get("validation", {})
    if validation:
        print(f"  Grounded explanation accuracy: {validation.get('grounded_explanation_accuracy', 'N/A')}")
        fab = validation.get("fabricated_count", 0)
        if fab > 0:
            print(f"  ⚠️  {fab} fabricated reference(s) were caught and removed.")
    print(f"  Tokens used: {digest_result.get('input_tokens', '?')} in / {digest_result.get('output_tokens', '?')} out")
    print()

    # 6. Print the digest
    print("=" * 60)
    print(digest_result["digest_markdown"])
    print("=" * 60)
    print()

    # 7. Ask for ratings on uncertain papers
    uncertain_ids = digest_result.get("uncertain_paper_ids", [])
    if uncertain_ids:
        print(f"I was uncertain about {len(uncertain_ids)} paper(s).")
        print("Rate them now? (or skip and rate later with `python run.py rate`)")
        print()
        for uid in uncertain_ids[:3]:  # never more than 3
            matching = [s for s in scored if s["paper_id"] == uid]
            title = matching[0]["title"] if matching else uid
            answer = input(f"  [{uid}] {title[:60]}... useful? (+1/-1/skip): ").strip()
            if answer in ("+1", "1", "y", "yes"):
                r = tool_record_rating(state, paper_id=uid, rating=1)
                print(f"    → {r.get('visible_change', 'recorded')}")
            elif answer in ("-1", "-1", "n", "no"):
                r = tool_record_rating(state, paper_id=uid, rating=-1)
                print(f"    → {r.get('visible_change', 'recorded')}")
            else:
                print("    → skipped")
        print()

    print("Done. Your digest is saved at:", digest_path)
    html_path = digest_result.get("digest_html_path")
    if html_path:
        print()
        print(f"HTML version with click tracking: {html_path}")
        print(f"  1. Run:  python {DATA_DIR}/click_server.py")
        print(f"  2. Open: {html_path} in your browser")
        print(f"  Paper clicks are logged automatically — no manual tracking needed.")
    print()
    print("Next steps:")
    print("  - Run again next week:  python run.py digest")


def cmd_rate(paper_id: str, rating: int) -> None:
    state = _state()
    result = tool_record_rating(state, paper_id=paper_id, rating=rating)
    if result.get("ok"):
        print(result["visible_change"])
    else:
        print(f"ERROR: {result.get('error')}")


def cmd_click(paper_id: str) -> None:
    state = _state()
    result = tool_record_clickthrough(state, paper_id=paper_id)
    if result.get("ok"):
        print(f"Click recorded for {paper_id}.")
    else:
        print(f"ERROR: {result.get('error')}")


def cmd_drift() -> None:
    state = _state()
    result = tool_check_drift(state)
    print(json.dumps(result, indent=2, default=str))


def cmd_profile() -> None:
    state = _state()
    result = tool_get_profile(state)
    if not result["exists"]:
        print("No profile. Run onboarding first.")
        return
    p = result["profile"]
    print("Your profile:")
    print("-" * 60)
    print(p["description"])
    print("-" * 60)
    print(f"Categories: {', '.join(p['categories'])}")
    print(f"Interests:  {', '.join(p['stated_interests'])}")
    print(f"Created:    {p['created_at']}")
    print(f"Updated:    {p['updated_at']}")

    # Show memory stats
    mem = state.memory
    print(f"\nPapers in memory: {len(mem)}")
    ratings = state.profile_store.load_ratings()
    clicks = state.profile_store.load_clicks()
    print(f"Ratings logged:   {len(ratings)}")
    print(f"Clicks logged:    {len(clicks)}")


def cmd_edit_profile() -> None:
    state = _state()
    profile = state.profile_store.load_profile()
    if profile is None:
        print("No profile. Run onboarding first.")
        return
    print("Current profile description:")
    print("-" * 60)
    print(profile.description)
    print("-" * 60)
    print()
    print("Type your new description (or press Enter to keep current):")
    new_desc = input("> ").strip()
    if new_desc:
        profile.description = new_desc
        state.profile_store.save_profile(profile)
        print("Updated.")
    else:
        print("No change.")

    print()
    print(f"Current categories: {', '.join(profile.categories)}")
    print("Type new categories comma-separated (or Enter to keep):")
    new_cats = input("> ").strip()
    if new_cats:
        profile.categories = [c.strip() for c in new_cats.split(",") if c.strip()]
        state.profile_store.save_profile(profile)
        print(f"Updated categories: {', '.join(profile.categories)}")


def cmd_eval() -> None:
    """Run the evaluation harness."""
    from eval.run_eval import main as eval_main
    eval_main()


# === CLI dispatch ===

HELP = textwrap.dedent("""\
    Nanobot Research Digest

    Main workflow:
      python run.py onboard <id> [<id> ...]    Onboard from arXiv papers (first time)
      python run.py digest [--days N]          Generate digest (ratings asked inline)
      python data/click_server.py              Start click tracker for digest.html

    Utilities:
      python run.py profile                    View current profile
      python run.py edit-profile               Edit profile interactively
      python run.py drift                      Check interest drift
      python run.py eval                       Run evaluation harness
      python run.py rate <id> <+1|-1>          Manually rate (optional)
      python run.py click <id>                 Manually log click (fallback)

    Environment:
      DEEPSEEK_API_KEY    Required. Get at https://platform.deepseek.com

    First run:
      1. export DEEPSEEK_API_KEY=sk-...
      2. python run.py onboard 2408.11049 2502.10424 2504.11320
      3. python run.py digest
      4. python data/click_server.py &
      5. open data/digest.html
""")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print(HELP)
        sys.exit(0)

    cmd = sys.argv[1]

    if cmd == "onboard":
        if len(sys.argv) < 3:
            print("Usage: python run.py onboard <paper_id> [<paper_id> ...]")
            print("Example: python run.py onboard 2310.06825 2401.04088 2403.09611")
            sys.exit(1)
        cmd_onboard(sys.argv[2:])

    elif cmd == "digest":
        days = 7
        if "--days" in sys.argv:
            idx = sys.argv.index("--days")
            if idx + 1 < len(sys.argv):
                days = int(sys.argv[idx + 1])
        cmd_digest(days=days)

    elif cmd == "rate":
        if len(sys.argv) < 4:
            print("Usage: python run.py rate <paper_id> <+1|-1>")
            sys.exit(1)
        paper_id = sys.argv[2]
        rating = int(sys.argv[3].replace("+", ""))
        cmd_rate(paper_id, rating)

    elif cmd == "click":
        if len(sys.argv) < 3:
            print("Usage: python run.py click <paper_id>")
            sys.exit(1)
        cmd_click(sys.argv[2])

    elif cmd == "drift":
        cmd_drift()

    elif cmd == "profile":
        cmd_profile()

    elif cmd == "edit-profile":
        cmd_edit_profile()

    elif cmd == "eval":
        cmd_eval()

    else:
        print(f"Unknown command: {cmd}")
        print(HELP)
        sys.exit(1)


if __name__ == "__main__":
    main()