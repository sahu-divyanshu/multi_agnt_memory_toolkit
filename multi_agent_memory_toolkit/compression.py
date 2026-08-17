"""
Section 3, parts 2 and 3. Part 1 (rolling summarization) lives in
budgeting.py's "summarize" strategy - it's the same SUMMARIZE_PROMPT,
just applied automatically when the budget fills rather than manually.
"""
import json
import math
import time
from dataclasses import dataclass, field

from . import config
from .llm_client import call_llm

EXTRACTION_SYSTEM = """You are a memory extraction agent. Your job is to read a set of conversation turns and extract discrete episodic memories worth retaining for long-term agent memory.

For each episode you extract, output a JSON object with this structure:
{
  "summary": "One sentence describing what happened or was decided",
  "entities": ["list", "of", "key", "names", "identifiers", "or", "concepts"],
  "decisions": ["Any explicit decisions or conclusions reached"],
  "open_items": ["Unresolved questions or follow-up actions"],
  "importance": 0.0-1.0,
  "tags": ["topical", "tags"],
  "timestamp_hint": "approximate time reference if mentioned, else null"
}

Extraction rules:
- Only extract episodes with lasting relevance. Skip small talk, filler, and reasoning that did not lead to a decision or fact.
- One episode per distinct event, decision, or piece of learned context. Do not bundle unrelated things into one episode.
- Importance scoring: 1.0 = critical decision or hard constraint; 0.7 = useful preference or pattern; 0.4 = context that may matter later; below 0.3 = do not extract.
- Preserve names, numbers, and identifiers exactly as stated. Do not paraphrase facts.

Return ONLY a JSON array of these objects, no preamble, no markdown fences."""


@dataclass
class ExtractedEpisode:
    summary: str
    entities: list
    decisions: list
    open_items: list
    importance: float
    tags: list
    timestamp_hint: str | None
    created_at: float = field(default_factory=time.time)
    access_count: int = 0


async def extract_episodes(conversation_turns: list[str]) -> list[ExtractedEpisode]:
    """Section 3.2: hierarchical memory consolidation. Pulls discrete,
    tagged, importance-scored episodes out of raw turns - the extraction
    rules' own importance thresholds are enforced here in code too, as a
    defensive floor in case the model doesn't fully respect the prompt."""
    raw = await call_llm(
        system=EXTRACTION_SYSTEM, user="\n".join(conversation_turns), temperature=0.0, max_tokens=1500,
    )
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        return []

    episodes = []
    for item in items:
        importance = float(item.get("importance", 0.0))
        if importance < config.MIN_IMPORTANCE_TO_EXTRACT:
            continue  # enforce the prompt's own "below 0.3 = do not extract" rule defensively
        episodes.append(ExtractedEpisode(
            summary=item.get("summary", ""), entities=item.get("entities", []),
            decisions=item.get("decisions", []), open_items=item.get("open_items", []),
            importance=importance, tags=item.get("tags", []), timestamp_hint=item.get("timestamp_hint"),
        ))
    return episodes


def current_retention_score(episode: ExtractedEpisode, now: float | None = None) -> float:
    """Section 3.3: importance-weighted retention with decay. Combines the
    episode's base importance with exponential time decay and a frequency
    boost from repeated access - a memory that's old but keeps getting
    looked up stays relevant longer than one that's old and ignored."""
    now = now or time.time()
    age_days = (now - episode.created_at) / 86400
    half_life = config.MEMORY_DECAY_HALF_LIFE_DAYS
    decay_factor = math.pow(0.5, age_days / half_life) if half_life > 0 else 1.0
    frequency_boost = min(0.3, episode.access_count * 0.05)  # capped so frequent access can't fully override decay
    return min(1.0, episode.importance * decay_factor + frequency_boost)


def should_forget(episode: ExtractedEpisode, threshold: float = 0.15, now: float | None = None) -> bool:
    return current_retention_score(episode, now) < threshold
