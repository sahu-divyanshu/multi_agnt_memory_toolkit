"""
Section 1: four different memory types, each with a genuinely different
retrieval mechanism - the point of building all four side by side is that
the choice of WHICH one to use is itself the design decision, not just an
implementation detail.
"""
import json
import time
from dataclasses import dataclass, field

import numpy as np

from .llm_client import call_llm, embed


# =====================================================================
# 1. In-context memory - just "whatever's currently in the window."
# No retrieval step at all; the tracker here exists purely to know
# when it's time to compress (handed off to budgeting.py/compression.py).
# =====================================================================
@dataclass
class InContextMemory:
    turns: list[str] = field(default_factory=list)

    def add(self, turn: str) -> None:
        self.turns.append(turn)

    def as_text(self) -> str:
        return "\n".join(self.turns)

    def approx_token_count(self) -> int:
        return len(self.as_text()) // 4  # crude chars/4 estimate, consistent with the Lecture 3 project


# =====================================================================
# 2. External key-value memory - exact match only. You must already
# know the key. No fuzzy search, no embeddings, no "find something like X."
# =====================================================================
@dataclass
class ExternalKVMemory:
    _store: dict = field(default_factory=dict)

    def write(self, key: str, value, task_id: str = "", agent_id: str = "") -> None:
        """Section 4's reliable-retrieval practices baked in directly:
        canonical key, tagged with task/agent/timestamp."""
        self._store[key] = {"value": value, "task_id": task_id, "agent_id": agent_id, "written_at": time.time()}

    def read(self, key: str):
        """Exact match ONLY - this is the whole point of this memory type.
        Returns None if you don't know the exact key, no matter how close
        a similar key might be."""
        entry = self._store.get(key)
        return entry["value"] if entry else None

    def range_lookup(self, key_prefix: str) -> list[tuple[str, dict]]:
        """Section 4's third reliable-retrieval practice: range lookups,
        so old decisions can be reviewed rather than blindly re-derived."""
        return [(k, v) for k, v in self._store.items() if k.startswith(key_prefix)]


# =====================================================================
# 3. Vector memory - semantic retrieval, with the notes' explicit warning
# built in as actual code: top-K is NOT ground truth. Every candidate gets
# reviewed by an agent call before being trusted, not blindly accepted.
# =====================================================================
RELEVANCE_JUDGE_SYSTEM = """You are a strict relevance judge. Given a query and a
candidate memory retrieved by semantic search, judge whether the following
candidate memory is ACTUALLY relevant and not a false positive vector match.
Return ONLY valid JSON: {"relevant": true or false, "reasoning": "<one sentence>"}"""


@dataclass
class VectorMemory:
    _entries: list = field(default_factory=list)  # list[dict]: {"text", "vector"}

    async def write(self, text: str) -> None:
        vec = await embed(text, is_query=False)
        self._entries.append({"text": text, "vector": np.array(vec, dtype=np.float32)})

    async def search(self, query: str, top_k: int = 5, verify_with_agent: bool = True) -> list[dict]:
        if not self._entries:
            return []
        query_vec = np.array(await embed(query, is_query=True), dtype=np.float32)
        sims = [(e, float(np.dot(e["vector"], query_vec) /
                           (np.linalg.norm(e["vector"]) * np.linalg.norm(query_vec) + 1e-9)))
                for e in self._entries]
        sims.sort(key=lambda x: x[1], reverse=True)
        candidates = sims[:top_k]

        if not verify_with_agent:
            return [{"text": e["text"], "score": s, "verified": None} for e, s in candidates]

        # --- The notes' explicit warning, implemented: don't trust top-K
        # blindly. Pass each candidate through an agent judgment and only
        # keep the ones actually confirmed relevant. ---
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


# =====================================================================
# 4. Episodic memory - a SEQUENCE, not a bag of facts. Deliberately keeps
# order and causal links (`caused_by`) intact, which is exactly what the
# notes warn you lose if you flatten episodes into embeddings.
# =====================================================================
@dataclass
class Episode:
    episode_id: str
    summary: str
    timestamp: float
    caused_by: str | None = None  # episode_id of the episode that led to this one, if any


@dataclass
class EpisodicMemory:
    episodes: list = field(default_factory=list)  # list[Episode], in true chronological order

    def add(self, episode_id: str, summary: str, caused_by: str | None = None) -> Episode:
        ep = Episode(episode_id=episode_id, summary=summary, timestamp=time.time(), caused_by=caused_by)
        self.episodes.append(ep)
        return ep

    def causal_chain(self, episode_id: str) -> list:
        """Walks backward through caused_by links - this is the exact
        capability the notes say you LOSE if you compress episodes into a
        single embedding. A vector similarity search cannot answer
        'what sequence of events led to this' - only an explicit chain can."""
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
