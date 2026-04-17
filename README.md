# Nanobot Research Digest

A semi-autonomous research triage agent for ML practitioners. Built as an
MCP server on top of [nanobot](https://github.com/nanobot-ai/nanobot).

Each week, the system produces a short digest that tells you: what's new in
your tracked areas, which of those papers are relevant to you specifically,
and why — grounded in papers you have actually read before.

## Background

Most researchers spend 3–6 hours per week scanning new papers. The part that
takes time is not finding papers. It is deciding whether each one matters to
you, given what you already know and what you are working on right now.

Existing tools address different parts of this problem but all leave the
final decision to the user:

| Tool | What it does | What it doesn't do |
|---|---|---|
| arxiv-sanity | Ranks papers by SVM on your library | No summaries, no explanation of *why* a paper is relevant to you |
| Semantic Scholar | Citation-graph recommendations | Surfaces established work, not new papers; generic "why recommended" |
| Google Scholar alerts | Keyword-based notifications | Zero personalization beyond the keyword; high noise |
| LLM summarizers | Generic paper summaries | Same summary for every reader; no memory of what you've read |

This project adds the missing layer: **personalized relevance judgment**.
Each paper in the digest comes with a one-line rationale that either cites
a specific prior paper from your reading history, or explicitly marks the
candidate as a new direction. Generic statements like "important for the
field" are not generated.

## What makes this hard

Four problems shape every design decision in this system:

**Cold start without useful signal.** A new user has no rating history and
no click data. Keyword-based onboarding ("I'm interested in RL") produces
profiles too vague to score against. The system instead seeds from real
papers the user has read, extracting an interest profile from artifacts
rather than self-report.

**Feedback fatigue.** Asking users to rate 8 papers every Monday kills the
loop by week 3. The system treats paper clicks as the primary signal
(implicit, zero-friction) and only asks for explicit ratings on the 1–3
papers where the scorer was genuinely uncertain.

**Interest drift.** A researcher who pivots from training to inference
optimization will get increasingly irrelevant digests if the profile is
static. Exponential decay handles gradual drift; a cosine-divergence
monitor catches sharp pivots and surfaces a proactive check-in.

**Hallucinated grounding.** LLMs will confidently cite prior papers that
don't exist in the user's memory. The system pre-retrieves a whitelist of
candidate prior papers before generation and validates every quoted title.

## How it works

The agent follows a fixed multi-step workflow each week:

1. **Fetch** — pull new arXiv papers from tracked categories (last 7 days)
2. **Filter** — embedding similarity against a weighted interest vector
   built from decayed rating and click-through history
3. **Score** — LLM reranks the top 20 candidates with the user's
   natural-language profile in context
4. **Ground** — for each top-8 paper, retrieve the most relevant prior
   papers from the user's vector memory
5. **Synthesize** — generate the digest with grounded rationales; a
   post-generation step validates every quoted title against the memory
   whitelist and removes fabrications
6. **Learn** — click-throughs (primary signal) and optional ratings on
   uncertain papers feed back into the interest profile

The planning is deterministic — the steps do not change between runs. The
reasoning within each step (scoring, grounding, synthesis) is where the LLM
does its work. Dynamic planning would add latency and failure modes for a
workflow that is inherently stable.

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                   nanobot (host)                     │
│  LLM loop · system prompt · tool orchestration       │
└───────────────────────┬──────────────────────────────┘
                        │ MCP
                        ▼
┌──────────────────────────────────────────────────────┐
│           research_digest MCP server                 │
│                                                      │
│  onboard_from_papers   seed profile from real papers │
│  fetch_candidates      arXiv API, configurable window│
│  score_candidates      embedding + LLM hybrid rerank │
│  generate_digest       grounded rationale synthesis  │
│  record_clickthrough   primary behavioral signal     │
│  record_rating         active learning on uncertain  │
│  check_drift           cosine divergence monitor     │
└───────────────┬──────────────────────────┬───────────┘
                │                          │
                ▼                          ▼
      ┌──────────────────┐      ┌──────────────────────┐
      │ Profile (JSON)   │      │ Vector store (FAISS) │
      │ + rating history │      │ rated paper embeds   │
      │ + click log      │      │ + metadata sidecar   │
      └──────────────────┘      └──────────────────────┘
```

## Design notes

**Onboarding seeds from real papers, not keyword tags.** Users paste 3–5
arXiv IDs of papers they actually cared about. The system infers a
natural-language interest profile, shows it back for editing, and labels
the first digest as calibration. This avoids the cold-start problem where
vague keywords like "RL, LLMs, agents" produce useless results.

**Click-through over explicit ratings.** The digest is generated as an HTML
file where each paper link routes through a local tracking server
(`localhost:9753/click/<paper_id>`). The user clicks papers normally; the
server logs the paper ID and timestamp to `clicks.jsonl`, then redirects to
arXiv. No manual tracking needed. If the tracking server is not running,
links fall back to plain arXiv URLs. Explicit ratings are only requested for
papers where the scorer was genuinely uncertain (scores in [0.4, 0.6]) —
never more than 3 per digest, and the system shows what changed after each
rating so feedback feels worthwhile.

**Exponential decay on history.** A rating from 60 days ago counts half as
much as today's. This handles gradual interest shifts automatically. For
sharp pivots, a drift detector monitors cosine distance between recent
activity and the stored profile, and proactively surfaces a check-in when
divergence exceeds threshold for 2+ consecutive weeks.

**Fabrication prevention at generation time.** Before the LLM writes each
rationale, the system pre-retrieves candidate prior papers from memory and
passes them as a whitelist. After generation, every quoted title is validated
against the whitelist. Fabricated references are caught and removed before
the user sees the digest.

## Evaluation

Three metrics, measured by a local eval harness (`python run.py eval`).

### Grounded explanation accuracy

The hardest metric in this system and the one most projects in this space
don't attempt. It measures whether each personalized rationale correctly
cites a real prior paper from memory, or correctly says "new direction" when
no relevant prior exists.

This is not a retrieval problem — the retriever finds relevant prior papers
reliably. It is a generation faithfulness problem: given a whitelist of real
prior papers, does the LLM (a) pick the right one, (b) describe the
connection accurately, and (c) resist fabricating a reference when none of
the priors fit?

The eval set contains 7 cases, each testing a different failure
mode:

```
Eval harness results (all 7 judgments correct):

  ✓ Correct reference to MagicDec (2408.11049)
  ✓ Correct new-direction marking
  ✓ Correct reference to QuantSpec (2502.10424)
  ✗ Caught fabrication: "FlashKV: Sub-Linear Attention" — not in memory
  ✗ Caught wrong reference: cited WAIT instead of MagicDec
  ✗ Caught missing grounding: generic rationale where specific prior existed
  ✗ Caught unnecessary grounding: cited a real paper where "new direction"
    was the right answer
```

The harness correctly identified all 4 failure types — fabrication, wrong
citation, missing citation, and over-citation. These test cases are
intentionally adversarial: they represent the specific failure modes that
LLM-generated rationales exhibit in practice. The eval set will grow as real
system-generated rationales are added during use.

**Current bottleneck:** Retrieval precision is not the problem. Grounded
rationale consistency is — the synthesizer finds the right prior papers but
sometimes picks the wrong one, omits the grounding entirely, or fabricates
a connection where it should say "new direction." This is where prompt
iteration effort is focused.

### Precision@8

Whether the two-stage scorer (embedding filter → LLM rerank) puts the right
papers in the top 8. Test set contains 12 real arXiv papers (7 relevant, 5
irrelevant) for a simulated user profile focused on efficient LLM inference,
KV-cache optimization, and speculative decoding.

The irrelevant papers are deliberately from adjacent categories — agent
planning, agent architecture surveys — not random noise. They share arXiv
categories (cs.CL, cs.LG) and venues with the relevant papers, so the
scorer must distinguish "same conference, wrong subfield."

| Relevant | Not relevant |
|---|---|
| MagicDec (2408.11049) | LLM agent planning survey (2402.02716) |
| QuantSpec (2502.10424) | AI Agents survey (2503.12687) |
| AsyncTLS (2604.07815) | TPTU agent framework (2308.03427) |
| WAIT algorithm (2504.11320) | Plan-and-Act web agents (2503.09572) |
| PLENA (2509.09505) | Agent Systems survey (2601.01743) |
| SpecPV (2512.02337) | |
| LLM inference hardware (2601.05047) | |

Precision@8 requires a live LLM call for the rerank step. Run with
`DEEPSEEK_API_KEY` set to get numbers.

### Hallucination rate

Extracts proper nouns and numeric claims from generated summaries, checks
each against the source abstract. Populates as digests are generated and
added to the test set.

## Quick start

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY=sk-...

# Onboard with papers you have actually read
python run.py onboard 2408.11049 2502.10424 2504.11320

# Generate the digest (~30-60 seconds)
python run.py digest

# Start the click tracker, then open the digest in a browser
python data/click_server.py &
open data/digest.html            # macOS; use xdg-open on Linux

# Run the eval harness
python run.py eval
```

See [RUNBOOK.md](RUNBOOK.md) for the full operating guide.

## Project structure

```
nanobot-research-digest/
├── run.py                    # standalone CLI (no nanobot dependency)
├── nanobot.yaml              # MCP host config
├── config/
│   └── system_prompt.md      # agent workflow rules
├── mcp_server/
│   ├── server.py             # MCP tool registration + onboarding
│   ├── arxiv_client.py       # arXiv API
│   ├── profile.py            # user profile, ratings, clicks, drift
│   ├── memory.py             # FAISS vector store
│   ├── scorer.py             # two-stage relevance scoring
│   ├── synthesizer.py        # grounded rationale generation
│   ├── html_digest.py        # HTML digest with click-tracking links
│   └── llm.py                # DeepSeek client (OpenAI-compatible)
├── eval/
│   ├── run_eval.py           # evaluation harness
│   ├── metrics.py            # precision@k, hallucination, grounding
│   ├── labeled_set.json      # 12 real arXiv papers
│   └── grounded_set.json     # 7 grounded-rationale test cases
└── data/                     # created at runtime
    ├── profile.json
    ├── ratings.jsonl
    ├── clicks.jsonl
    ├── digest.md
    ├── digest.html           # click-tracked version
    ├── click_server.py       # auto-generated tracking server
    └── vector_store/
```

## License

MIT
