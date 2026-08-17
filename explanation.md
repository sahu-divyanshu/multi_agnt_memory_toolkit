# How This Project Actually Works — Explained in Plain English

Every memory type and coordination pattern from Lecture 4, walked through
file by file. Read Section 1 for the map, then Section 11 (the incident
case study) is the payoff — it's where almost every earlier piece gets
reused for real.

---

## 1. The cast of files

| File | Job, in one line |
|---|---|
| `config.py` | Every tunable number, in one place |
| `llm_client.py` | The only place that calls Gemini — generation AND embeddings |
| `mock_backend.py` | Fakes both for offline testing |
| `memory_architectures.py` | Section 1 — all four memory types |
| `budgeting.py` | Section 2 — context window management (evict/summarize/externalize) |
| `compression.py` | Section 3 — episode extraction + importance decay |
| `write_strategy.py` | Section 4 — persist-worthiness gating |
| `patterns/orchestrator_specialist.py` | Section 6 |
| `patterns/critic_refiner.py` | Section 7 |
| `patterns/mixture_of_agents.py` | Section 8 |
| `patterns/deadlock.py` | Section 9 |
| `incident_system/*` | **Section 10, the case study** |
| `appendix.py` | Dynamic spawning + blackboard |
| `cli.py` | The door you walk through to run any of this |

---

## 2. Section 1 — four memory types, one file, four genuinely different retrieval mechanisms

**External KV — exact match only. File: `memory_architectures.py`, lines 44–48**
```python
def read(self, key: str):
    """Exact match ONLY - this is the whole point of this memory type.
    Returns None if you don't know the exact key, no matter how close
    a similar key might be."""
    entry = self._store.get(key)
    return entry["value"] if entry else None
```
No fuzzy matching, no "close enough." If you don't have the exact key, you
get `None` — this is a deliberate limitation, not a missing feature. It's
what makes this memory type fast and deterministic, at the cost of needing
to already know what you're looking for.

**Vector memory — the notes' explicit warning, actually enforced in code, not just a comment. Lines 82–97:**
```python
verified = []
for e, score in candidates:
    raw = await call_llm(
        system=RELEVANCE_JUDGE_SYSTEM, user=f"Query: {query}\n\nCandidate memory: {e['text']}",
        temperature=0.0, max_tokens=100,
    )
    try:
        judgment = json.loads(raw)
        is_relevant = bool(judgment.get("relevant", False))
    except (json.JSONDecodeError, AttributeError):
        is_relevant = False
    verified.append({"text": e["text"], "score": score, "verified": is_relevant})
return [v for v in verified if v["verified"]]
```
This is the notes' "do not treat top-K as ground truth" instruction turned
into actual control flow. Every single candidate that comes back from the
vector similarity search gets a *second*, independent LLM call asking "is
this actually relevant, or a false-positive match?" — and anything not
confirmed gets dropped before it ever reaches the caller. Tested directly:
a deliberately labeled "false positive: unrelated fact about weather" entry
was correctly filtered out, while a genuinely relevant rate-limit fact was
kept.

**Episodic memory — order and causality preserved, not flattened. Lines 130–142:**
```python
def causal_chain(self, episode_id: str) -> list:
    """Walks backward through caused_by links - this is the exact
    capability the notes say you LOSE if you compress episodes into a
    single embedding."""
    chain = []
    current_id = episode_id
    by_id = {e.episode_id: e for e in self.episodes}
    seen = set()
    while current_id and current_id in by_id and current_id not in seen:
        seen.add(current_id)
        ep = by_id[current_id]
        chain.append(ep)
        current_id = ep.caused_by
    return list(reversed(chain))
```
Each episode can point at the episode that caused it (`caused_by`). Asking
"what led to this?" is a simple pointer-chasing walk here — something no
amount of vector similarity search could answer, since similarity search
has no concept of "before" or "because of," only "similar to."

---

## 3. Section 2 — budgeting, and what happens when the window actually fills up

**File: `budgeting.py`, lines 46–58**
```python
async def add_turn(self, turn: str, strategy: str = "summarize") -> None:
    self.memory.add(turn)

    if self.fill_fraction() < config.SUMMARIZE_AT_FRACTION:
        return  # still under budget, nothing to do

    if strategy == "evict":
        half = len(self.memory.turns) // 2
        self.evicted_count += half
        self.memory.turns = self.memory.turns[half:]
```
Nothing happens until the window crosses 80% full (`SUMMARIZE_AT_FRACTION`)
— this mirrors the notes' point that management is triggered by actual
pressure, not applied constantly. The `evict` strategy just drops the
oldest half — cheap, but exactly as risky as the notes warn: there's no
way to know if step 15 needed step 3's output. Tested directly: a 20-turn
run with a 200-token budget correctly evicted the first 10 turns once the
threshold was crossed.

**The `summarize` strategy calls the exact SUMMARIZE_PROMPT from the notes — lines 60–66:**
```python
elif strategy == "summarize":
    old_half = self.memory.turns[: len(self.memory.turns) // 2]
    recent_half = self.memory.turns[len(self.memory.turns) // 2:]
    summary = await call_llm(
        system=SUMMARIZE_SYSTEM, user="\n".join(old_half), temperature=0.0, max_tokens=400,
    )
    self.summarized_count += len(old_half)
    self.memory.turns = [f"[SUMMARY of {len(old_half)} earlier turns]\n{summary}"] + recent_half
```
Only the *older* half gets compressed — recent turns stay verbatim. This is
deliberate: the notes' point about summarization being "safer" specifically
applies to older context that's less likely to need exact recall; keeping
recent turns raw preserves the detail most likely to still matter.

---

## 4. Section 3 — extraction with a real importance floor, and decay math that's actually exponential

**File: `compression.py`, lines 47–58**
```python
async def extract_episodes(conversation_turns: list[str]) -> list[ExtractedEpisode]:
    raw = await call_llm(system=EXTRACTION_SYSTEM, user="\n".join(conversation_turns), ...)
    items = json.loads(raw)

    episodes = []
    for item in items:
        importance = float(item.get("importance", 0.0))
        if importance < config.MIN_IMPORTANCE_TO_EXTRACT:
            continue  # enforce the prompt's own "below 0.3 = do not extract" rule defensively
```
The extraction prompt already *tells* the model not to bother extracting
anything below 0.3 importance — this line enforces that same rule again in
code, as a defensive floor in case the model doesn't fully comply. Tested
directly: a mock response containing one importance-1.0 episode and one
importance-0.1 "filler" episode correctly kept only the first.

**The decay formula — lines 70–77:**
```python
def current_retention_score(episode: ExtractedEpisode, now: float | None = None) -> float:
    now = now or time.time()
    age_days = (now - episode.created_at) / 86400
    half_life = config.MEMORY_DECAY_HALF_LIFE_DAYS
    decay_factor = math.pow(0.5, age_days / half_life) if half_life > 0 else 1.0
    frequency_boost = min(0.3, episode.access_count * 0.05)
    return min(1.0, episode.importance * decay_factor + frequency_boost)
```
This is genuine exponential decay, not a rough approximation — verified
directly: an episode exactly one half-life old (30 days, by default)
scored *exactly* 0.5 of its original importance, and an episode 10
half-lives old (300 days) scored 0.001, correctly triggering
`should_forget`. The `frequency_boost` is capped at 0.3 specifically so
that repeated access can slow decay but never fully override it — an old,
frequently-referenced fact still eventually fades if nothing reinforces it
further.

---

## 5. Section 4 — staging makes "only persist confirmed state" enforceable, not just a convention

**File: `write_strategy.py`, lines 40–48**
```python
async def confirm(self, key: str, task_id: str = "", agent_id: str = "") -> bool:
    if key not in self._staging:
        return False
    entry = self._staging.pop(key)
    worth_it, _reasoning = await self.should_persist(entry["description"])
    if not worth_it:
        self.rejected_count += 1
        return False
    self.store.write(key, entry["value"], task_id=task_id, agent_id=agent_id)
    return True
```
Nothing reaches the *real* store (`self.store`, an `ExternalKVMemory`)
except through this one function, and it only writes if two things are
both true: the entry was explicitly staged, and an LLM judge confirms it's
actually worth keeping. Tested directly: a real decision ("rate limit
policy for customer 42") got confirmed and landed in the store; a labeled
"small talk filler" got correctly rejected and never touched the store at
all — `rejected_count` incremented instead.

---

## 6. Section 6 — Orchestrator-Specialist: synthesis from claims, not full outputs

**File: `patterns/orchestrator_specialist.py`, lines 96–102**
```python
claims_bundle = "\n\n".join(f"[{r.specialist}]\n{r.key_claims}" for r in results)
final_answer = await call_llm(
    system=SYNTHESIZE_SYSTEM, user=f"Original task: {task}\n\nSpecialist key claims:\n{claims_bundle}",
    temperature=0.2, max_tokens=800,
)
```
Notice this builds the final synthesis prompt from `r.key_claims` — a
short, extracted bullet list per specialist — not `r.output`, each
specialist's full raw answer. This is the concrete fix for the "context
window overflow during assembling" failure mode the notes call out:
condensing before the final synthesis step is what keeps that step from
blowing its own budget when there are several specialists involved.

**Routing validation — lines 68–74:**
```python
misrouted, corrected = False, None
if validate_routing:
    correctly_routed, corrected = await _validate_routing(specialist, subtask_text)
    misrouted = not correctly_routed
    if misrouted and corrected:
        specialist = corrected  # re-route before dispatching
```
A subtask's routing gets independently double-checked *before* it's
dispatched, not after — if the validator disagrees with the orchestrator's
initial choice, the subtask gets silently re-routed to the corrected
specialist rather than being run against the wrong one.

---

## 7. Section 7 — Critic-Refiner: convergence driven by specific feedback

**File: `patterns/critic_refiner.py`, lines 51–66**
```python
for i in range(max_iterations):
    raw = await call_llm(system=CRITIC_SYSTEM, user=f"...Output to evaluate:\n{output}", ...)
    verdict = json.loads(raw)
    meets_standard = bool(verdict.get("meets_standard", False))
    score = float(verdict.get("score", 0.0))
    feedback = str(verdict.get("feedback", ""))
    iterations.append(...)

    if meets_standard or score >= quality_threshold:
        return CriticRefinerResult(final_output=output, converged=True, iterations=iterations)

    output = await call_llm(system=REFINE_SYSTEM, user=f"...Critic feedback:\n{feedback}", ...)
```
Every iteration, the critic's *specific* feedback text gets fed directly
into the next refine call — not just a pass/fail signal. Tested end to
end: iteration 0 got a specific critique ("does not address edge case X —
add handling for it"), and iteration 1's revised output correctly passed.
The loop is causal by construction here — refine can't run until critique
finishes, matching Section 7's "not parallel" framing directly.

---

## 8. Section 8 — Mixture of Agents: genuinely parallel, genuinely independent

**File: `patterns/mixture_of_agents.py`, lines 34–41**
```python
async def run_mixture_of_agents(task: str, personas: list[str] | None = None) -> MixtureResult:
    personas = personas or DEFAULT_PERSONAS[: config.DEFAULT_NUM_PROPOSERS]
    proposals = await asyncio.gather(*[_propose(task, p) for p in personas])
    bundle = "\n\n".join(f"[{p['persona']}]\n{p['answer']}" for p in proposals)
    final_answer = await call_llm(system=AGGREGATOR_SYSTEM, user=f"Task: {task}\n\nProposals:\n{bundle}", ...)
    return MixtureResult(..., total_llm_calls=len(personas) + 1)
```
`asyncio.gather` fires every proposer at once, each with its own persona
and zero shared context between them — genuine independence, not sequential
calls dressed up as parallel. `total_llm_calls = len(personas) + 1` makes
the notes' "cost scales linearly with proposer count" concrete: 3 proposers
means 4 total calls, tracked and reported, not just asserted.

---

## 9. Section 9 — Deadlock: proving the cycle actually deadlocks, and that a supervisor actually breaks it

**File: `patterns/deadlock.py`, lines 42–58**
```python
for i in range(max_iterations):
    if supervisor is not None:
        decision = supervisor(history)
        if decision is not None:
            return HandoffResult(steps=history, outcome="supervisor_decided", final_decision=decision)

    step = agents[current_agent](history)
    history.append(step)

    if step.converged:
        return HandoffResult(steps=history, outcome="converged", final_decision=step.action)

    current_agent = [a for a in agents if a != current_agent][0]
```
The supervisor check happens *first*, every iteration — it can break the
loop at any point regardless of what the agents themselves believe.
Tested directly with the notes' own refund/shipping example: two agent
functions that each permanently wait on the other (`converged=False`,
always) genuinely hit `max_iterations_hit` after 6 steps when run without
a supervisor. Adding a supervisor that fires after 4 steps correctly broke
the exact same deadlock with an authoritative decision — proving all three
defenses (max iterations, explicit convergence flag, supervisor override)
independently, not just describing them.

---

## 10. Appendix — spawning as a fallback decision, and the blackboard's actual lock

**File: `appendix.py`, lines 60–70**
```python
def write(self, author: str, content) -> BlackboardEntry | None:
    if self._locked_by is not None and self._locked_by != author:
        self.conflicting_write_attempts += 1
        return None
    entry = BlackboardEntry(author=author, content=content, entry_id=self._next_id)
    self._next_id += 1
    self.entries.append(entry)
    return entry
```
A write from anyone other than the current lock-holder is rejected outright
— `None`, not a silent merge or a queued retry. Tested directly: with
`agent2` holding the lock, `agent1`'s write attempt was correctly blocked
and counted in `conflicting_write_attempts`, while `agent2`'s own write
(same author as the lock-holder) went through normally.

---

## 11. Section 10 — the incident case study, where everything above gets reused for real

**File: `incident_system/pipeline.py`, lines 94–115 — the full decision sequence:**
```python
async def process_alert(alert, dedup, lock, runbook_index) -> IncidentOutcome:
    if dedup.is_duplicate(alert):
        return IncidentOutcome(..., escalated=False, escalation_reason="duplicate_of_existing_incident", ...)

    triage = await triage_alert(alert, runbook_index)

    if triage.confidence < ESCALATION_CONFIDENCE_THRESHOLD:
        return IncidentOutcome(..., escalated=True, escalation_reason="low_triage_confidence", ...)

    if triage.recommended_action is None:
        return IncidentOutcome(..., escalated=False, escalation_reason=None, ...)

    if not lock.try_acquire(alert.service, holder=alert.condition):
        return IncidentOutcome(..., escalated=True, escalation_reason="infra_lock_conflict...", ...)

    return IncidentOutcome(..., action_taken=f"RECOMMENDED (not executed): {triage.recommended_action}", ...)
```
Four gates, checked in order, each one able to short-circuit the rest:
duplicate → low confidence → no action needed → infra conflict → finally,
a recommendation. This is Section 10's Key Highlights turned into actual
control flow, not just principles. **All four were tested against a real
4-alert batch**: an exact duplicate was caught and cost zero LLM calls; a
second alert targeting the *same service* under a *different condition*
was correctly blocked by the infra lock (not the dedup — a genuinely
different scenario, both defended); a low-signal alert correctly
escalated instead of guessing; and a high-confidence alert correctly
produced a recommendation.

**The execution gate — a deliberately separate, higher-bar function. File: `incident_system/main.py`, lines 30–38:**
```python
async def execute_with_approval(outcome, human_approved: bool) -> str:
    if not outcome.action_taken or outcome.escalated:
        return "nothing to execute"
    if not human_approved:
        return "BLOCKED: execution requires human approval (irreversible action) - not granted"
    return f"EXECUTED (simulated): {outcome.triage.recommended_action}"
```
`process_alert` never calls this function itself — it's invoked
separately, and only ever proceeds with `human_approved=True`. Tested both
ways: without approval, correctly blocked; with approval, correctly
"executed." This mirrors the notes' own structure — the base pipeline
recommends, and *actually acting* is kept as a distinct, explicit,
higher-trust step, matching both "augment, not replace" and the Lecture 3
human-in-the-loop pattern this deliberately echoes.

**Tool isolation, straight from Section 6, reused here at the tool-call level. File: `incident_system/pipeline.py`, lines 64–73:**
```python
async def gather_evidence(service: str, runbook_index: RunbookIndex, condition: str) -> dict:
    metrics, logs, deploys, flags, runbooks = await asyncio.gather(
        query_metrics(service), query_logs(service), query_deployment_history(service),
        query_feature_flags(service), runbook_index.search(condition, top_k=2),
    )
    return {"metrics": metrics, "logs": logs, "deploys": deploys, "flags": flags, "runbooks": runbooks}
```
All five evidence sources are fetched in parallel, and the runbook search
specifically routes through `VectorMemory.search(..., verify_with_agent=True)`
— meaning the case study's own runbook retrieval gets the exact same
top-K-isn't-ground-truth verification described in Section 1, not a
shortcut version. This was a specific gap flagged when the lecture notes
were originally explained — worth confirming it's actually true here: it
is, since `RunbookIndex.search` (in `tools.py`) delegates straight to
`VectorMemory.search`, and that function's default is
`verify_with_agent=True`.

---

## 12. Debugging this with `launch.json`

Open the project root in VS Code, Run and Debug, pick:
1. **"incident-demo (Mock Mode)"** — no key needed, steps through the full case study.
2. **"incident-demo (Real API, reads .env)"** — copy `.env.example` to `.env`, add your real key.
3. **"critic-refiner-demo (Mock Mode)"** — step through that pattern specifically.

**First breakpoint to set:** `incident_system/pipeline.py`, line 94
(`async def process_alert(...)`) — every gate described in Section 11
above runs in order from that function.
