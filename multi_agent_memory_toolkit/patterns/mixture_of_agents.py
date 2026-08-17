"""
Section 8: same task given to multiple independent proposer agents; an
aggregator synthesizes their outputs into one final answer. The notes'
own honest costs are tracked here too: token cost scales linearly with
proposer count, and this only pays off if the proposers are meaningfully
different (a `persona` per proposer, standing in for genuinely different
models/domains in a real deployment).
"""
import asyncio
from dataclasses import dataclass, field

from .. import config
from ..llm_client import call_llm

PROPOSER_SYSTEM_TEMPLATE = """You are answering as a {persona}. Give your independent
answer to the task, from that specific perspective. Do not reference other
possible perspectives - just give your own best answer."""

AGGREGATOR_SYSTEM = """You are aggregating independent answers to the same task from
several different proposers. Synthesize them into one best final answer,
noting where the proposers agreed and briefly noting any meaningful
disagreement rather than silently picking one side."""

DEFAULT_PERSONAS = ["a domain generalist", "a detail-oriented skeptic", "a risk-focused reviewer"]


@dataclass
class MixtureResult:
    task: str
    proposals: list = field(default_factory=list)  # [{"persona", "answer"}]
    final_answer: str = ""
    total_llm_calls: int = 0


async def _propose(task: str, persona: str) -> dict:
    answer = await call_llm(system=PROPOSER_SYSTEM_TEMPLATE.format(persona=persona), user=task,
                              temperature=0.4, max_tokens=400)
    return {"persona": persona, "answer": answer}


async def run_mixture_of_agents(task: str, personas: list[str] | None = None) -> MixtureResult:
    personas = personas or DEFAULT_PERSONAS[: config.DEFAULT_NUM_PROPOSERS]

    # Proposers run in parallel - genuinely independent, no shared context
    # between them, matching Section 8's "each proposer runs a full
    # agentic loop on the same task" framing (a single call here stands in
    # for "full loop" at this project's scale).
    proposals = await asyncio.gather(*[_propose(task, p) for p in personas])

    bundle = "\n\n".join(f"[{p['persona']}]\n{p['answer']}" for p in proposals)
    final_answer = await call_llm(
        system=AGGREGATOR_SYSTEM, user=f"Task: {task}\n\nProposals:\n{bundle}", temperature=0.2, max_tokens=600,
    )

    return MixtureResult(task=task, proposals=list(proposals), final_answer=final_answer,
                          total_llm_calls=len(personas) + 1)
