"""
Appendix. Two lighter-weight coordination concepts, kept in one file since
both are more about a DECISION/STRUCTURE than a heavy runtime.
"""
import json
from dataclasses import dataclass, field

from .llm_client import call_llm

# =====================================================================
# Dynamic Agent Spawning
# =====================================================================
COMPLEXITY_CHECK_SYSTEM = """You are an orchestrator deciding whether a subtask
exceeds the capabilities of your existing static set of specialist agents.
Given the subtask and the list of existing specialist domains, decide if a
NEW specialist needs to be spawned. Return ONLY valid JSON:
{"needs_new_agent": true or false, "reason": "<why>", "new_agent_domain": "<domain name or null>"}"""


@dataclass
class SpawnDecision:
    needs_new_agent: bool
    reason: str
    new_agent_domain: str | None


async def evaluate_spawn_need(subtask: str, existing_specialists: list) -> SpawnDecision:
    """The recommended adoption path from the notes, encoded directly:
    this only gets CALLED when a subtask has already failed/struggled with
    the static set - it's not consulted on every task. See appendix-demo
    in cli.py for how it's wired: static topology first, this only as a
    fallback once static has been observed to be insufficient."""
    raw = await call_llm(
        system=COMPLEXITY_CHECK_SYSTEM,
        user=f"Subtask: {subtask}\nExisting specialists: {existing_specialists}",
        temperature=0.0, max_tokens=150,
    )
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"needs_new_agent": False, "reason": "could not parse spawn decision", "new_agent_domain": None}
    return SpawnDecision(needs_new_agent=bool(data.get("needs_new_agent", False)),
                          reason=data.get("reason", ""), new_agent_domain=data.get("new_agent_domain"))


# =====================================================================
# Blackboard Architecture
# =====================================================================
@dataclass
class BlackboardEntry:
    author: str
    content: object  # free text OR a structured dict, per the notes' "what does a message look like" question
    entry_id: int


@dataclass
class Blackboard:
    """The shared global state every agent reads/writes to, instead of
    messaging each other directly. Includes the notes' two named real
    problems: single-point-of-contention writes (a lock here, standing in
    for a real synchronize-or-merge policy) and a relevance filter so
    agents don't have to take the ENTIRE blackboard as their prompt."""
    entries: list = field(default_factory=list)
    _next_id: int = 0
    _locked_by: str | None = None
    conflicting_write_attempts: int = 0

    def write(self, author: str, content) -> BlackboardEntry | None:
        if self._locked_by is not None and self._locked_by != author:
            # --- single point of contention: a conflicting write while
            # someone else holds the lock is rejected, not silently merged ---
            self.conflicting_write_attempts += 1
            return None
        entry = BlackboardEntry(author=author, content=content, entry_id=self._next_id)
        self._next_id += 1
        self.entries.append(entry)
        return entry

    def acquire_lock(self, author: str) -> bool:
        if self._locked_by is not None:
            return False
        self._locked_by = author
        return True

    def release_lock(self, author: str) -> None:
        if self._locked_by == author:
            self._locked_by = None

    def relevant_entries(self, keyword: str) -> list:
        """The 'expensive - every agent takes the entire blackboard'
        problem, mitigated: a cheap keyword filter standing in for a real
        relevance-scoping step, so an agent's prompt only includes what's
        actually pertinent rather than every entry ever written."""
        return [e for e in self.entries if keyword.lower() in str(e.content).lower()]
