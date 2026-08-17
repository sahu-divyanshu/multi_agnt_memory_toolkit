"""
Section 2: the context window IS working memory, and everything competes
for the same limited space. Three management strategies, implemented as
real, swappable behaviors over an InContextMemory.
"""
from dataclasses import dataclass, field

from . import config
from .llm_client import call_llm
from .memory_architectures import InContextMemory

SUMMARIZE_SYSTEM = """You are summarizing an agent conversation for memory compression.
Preserve:
- All decisions made and the reasoning behind them
- Numerical values, names, and identifiers exactly
- Open questions and unresolved issues
- Any constraints or requirements stated explicitly

Compress:
- Exploratory reasoning that did not lead to a decision
- Repeated restatements of the same point
- Conversational filler

Output format:
DECISIONS: [bullet list]
OPEN_ITEMS: [bullet list]
KEY_FACTS: [bullet list]
NARRATIVE: [1-2 paragraph prose summary]"""


@dataclass
class BudgetedMemory:
    """Wraps InContextMemory with an actual token budget and a chosen
    management strategy, so filling the window is something you can
    observe and react to instead of just hoping it never happens."""
    budget: int = field(default_factory=lambda: config.CONTEXT_TOKEN_BUDGET)
    memory: InContextMemory = field(default_factory=InContextMemory)
    evicted_count: int = 0
    summarized_count: int = 0
    externalized: list = field(default_factory=list)  # what got pushed to "external storage"

    def fill_fraction(self) -> float:
        return self.memory.approx_token_count() / self.budget if self.budget else 0.0

    async def add_turn(self, turn: str, strategy: str = "summarize") -> None:
        """strategy: "evict" | "summarize" | "externalize" """
        self.memory.add(turn)

        if self.fill_fraction() < config.SUMMARIZE_AT_FRACTION:
            return  # still under budget, nothing to do

        if strategy == "evict":
            # Section 2's own honest caveat: we don't know if a LATER step
            # will need an EARLIER step's output. This just evicts the
            # oldest half, accepting that risk.
            half = len(self.memory.turns) // 2
            self.evicted_count += half
            self.memory.turns = self.memory.turns[half:]

        elif strategy == "summarize":
            old_half = self.memory.turns[: len(self.memory.turns) // 2]
            recent_half = self.memory.turns[len(self.memory.turns) // 2:]
            summary = await call_llm(
                system=SUMMARIZE_SYSTEM, user="\n".join(old_half), temperature=0.0, max_tokens=400,
            )
            self.summarized_count += len(old_half)
            self.memory.turns = [f"[SUMMARY of {len(old_half)} earlier turns]\n{summary}"] + recent_half

        elif strategy == "externalize":
            half = len(self.memory.turns) // 2
            self.externalized.extend(self.memory.turns[:half])
            self.memory.turns = [f"[{half} earlier turns moved to external storage, retrievable on demand]"] + \
                                 self.memory.turns[half:]
        else:
            raise ValueError(f"unknown strategy: {strategy}")
