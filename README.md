# Multi-Agent Memory Toolkit - Lecture 4 Concepts, Implemented End to End

Every memory architecture and coordination pattern from "Multi-Agent Systems
and Memory" (Lecture 4), using Gemini for every LLM call (generation and
embeddings, `gemini-flash-latest` / `gemini-embedding-001`).

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your-key-here    # free at https://aistudio.google.com/apikey
```

## Test without spending quota first

```bash
MOCK_MODE=1 python3 -m multi_agent_memory_toolkit.cli incident-demo
```
Every command below was run this way and verified correct before delivery -
including catching and fixing a real bug along the way (see below).

## Commands, mapped to the lecture sections

| Command | Section | What it shows |
|---|---|---|
| `memory-demo` | 1 | KV exact-match, vector search with top-K verification, episodic causal chains |
| `budget-demo --strategy evict/summarize/externalize` | 2 | Context window filling and each management strategy |
| `compression-demo` | 3 | Episode extraction with importance filtering + exponential decay |
| `write-strategy-demo` | 4 | Persist-worthiness gating, confirmed-only writes |
| `orchestrator-demo --task "..."` | 6 | Split/dispatch/synthesize, routing validation |
| `critic-refiner-demo --task "..."` | 7 | Actionable feedback driving real convergence |
| `mixture-demo --task "..."` | 8 | Parallel proposers + aggregator |
| `deadlock-demo` | 9 | The notes' own refund/shipping cycle - hits max-iterations, then a supervisor breaks it |
| `appendix-demo` | Appendix | Dynamic spawning decision + blackboard locking/conflict |
| `incident-demo` | 10, the case study | Dedup, infra-lock conflict, confidence-gated escalation, execution approval gate |

Run any of them with `--verbose` for step-by-step logging.

## A bug found while testing (fixed before delivery)

`VectorMemory`'s relevance-judge system prompt line-wrapped across the exact
phrase the mock backend was matching on (a newline landed between "the
following" and "candidate memory," breaking the substring check). First
test run showed the vector search returning zero results even for a
genuinely relevant entry. Fixed by normalizing all whitespace before
matching in `mock_backend.py`, which also protects every other mock branch
in this file from the same class of bug going forward - confirmed by
re-running the exact test that caught it.

## Honest limitations

- **`incident_system/tools.py` uses a tiny fixed fake dataset** (2
  services) - this is about the triage loop's safety gates (dedup,
  confidence threshold, infra lock, execution approval), not a real
  observability integration.
- **The base incident pipeline never auto-executes remediation** - it only
  recommends. `execute_with_approval()` is a deliberately separate,
  explicitly-gated function requiring `human_approved=True`, matching the
  notes' own "augment, not replace" principle and Key Highlight #1
  (remediation actions can be irreversible).
- **Mock-mode reasoning is scripted, not real.** It proves the control flow
  (dedup fires, locks block conflicts, low confidence escalates, critic
  feedback drives convergence) - it does not prove Gemini will reason well
  about a real incident. Run with a real key before trusting triage output.
- **Free-tier Gemini rate limits are account-specific** - check
  `aistudio.google.com/rate-limit` before raising concurrency in
  `patterns/mixture_of_agents.py` or `incident_system/pipeline.py`'s
  parallel tool gathering.
