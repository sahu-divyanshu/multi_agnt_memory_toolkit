"""
Section 4: deciding what's worth persisting, and only writing confirmed
state - not speculative mid-thought state that's hard to clean up later.
"""
import json
from dataclasses import dataclass, field

from .llm_client import call_llm
from .memory_architectures import ExternalKVMemory

PERSIST_JUDGE_SYSTEM = """You decide whether a piece of agent state is worth
persisting to long-term memory. The rule: persist only decisions that would
change the behavior of this agent or a FUTURE agent execution. Do not persist
exploratory reasoning, small talk, or anything that wouldn't change what
happens next time. Return ONLY valid JSON:
{"should_persist": true or false, "reasoning": "<one sentence>"}"""


@dataclass
class WriteGatedMemory:
    """Wraps ExternalKVMemory with the actual write-strategy rules from
    Section 4: an LLM gate on WHAT to persist, and a status field enforcing
    WHEN (only confirmed state gets written under its real key - anything
    still pending sits in a separate staging area that never gets read by
    normal lookups)."""
    store: ExternalKVMemory = field(default_factory=ExternalKVMemory)
    _staging: dict = field(default_factory=dict)  # key -> pending value, not yet confirmed
    rejected_count: int = 0

    async def should_persist(self, description: str) -> tuple[bool, str]:
        raw = await call_llm(system=PERSIST_JUDGE_SYSTEM, user=description, temperature=0.0, max_tokens=100)
        try:
            data = json.loads(raw)
            return bool(data.get("should_persist", False)), str(data.get("reasoning", ""))
        except json.JSONDecodeError:
            return False, "could not parse judge response"

    def stage(self, key: str, value, description: str) -> None:
        """Write speculative/unconfirmed state to staging only - NOT to the
        real store. This is what makes 'only persist after confirmation'
        actually enforceable in code rather than just a convention."""
        self._staging[key] = {"value": value, "description": description}

    async def confirm(self, key: str, task_id: str = "", agent_id: str = "") -> bool:
        """Promote a staged entry to the real store, but ONLY if the
        persist-worthiness gate agrees it's actually worth keeping."""
        if key not in self._staging:
            return False
        entry = self._staging.pop(key)
        worth_it, _reasoning = await self.should_persist(entry["description"])
        if not worth_it:
            self.rejected_count += 1
            return False
        self.store.write(key, entry["value"], task_id=task_id, agent_id=agent_id)
        return True

    def discard(self, key: str) -> None:
        """A staged-but-never-confirmed entry (e.g. the subtask that
        produced it failed) is simply dropped - it never touched the real
        store, so there's nothing to clean up. This is the concrete payoff
        of staging: no partial/corrupt state ever reaches the real memory."""
        self._staging.pop(key, None)
