"""
Section 6: receive -> split -> dispatch -> assemble. The assembly step is
SYNTHESIS, not concatenation - and to avoid blowing the context budget at
that final step, specialists' full outputs get reduced to key claims first.
"""
import json
from dataclasses import dataclass, field

from ..llm_client import call_llm

SPLIT_SYSTEM = """You are an orchestrator. Split the given task into independent
subtasks, one per specialist domain. For each subtask, write a COMPLETE,
self-contained package - the specialist must never need to ask a clarifying
question. Return ONLY a JSON array of objects:
{"specialist": "<domain name>", "subtask": "<complete self-contained instructions>"}"""

CLASSIFY_VALIDATE_SYSTEM = """You are validating whether a subtask was routed to
the correct specialist domain. Return ONLY valid JSON:
{"correctly_routed": true or false, "correct_specialist_if_not": "<name or null>"}"""

SPECIALIST_SYSTEM_TEMPLATE = """You are a specialist in: {domain}.
Complete the following subtask. Be concise and specific."""

EXTRACT_CLAIMS_SYSTEM = """Extract the key factual claims from the following
specialist output, as a short bullet list. This is used to keep a final
synthesis step within budget without needing each specialist's full output."""

SYNTHESIZE_SYSTEM = """You are an orchestrator assembling specialist outputs into
one coherent final answer. This is SYNTHESIS, not concatenation - integrate
the key claims below into a single coherent response to the original task,
resolving any overlap or redundancy between specialists."""


@dataclass
class SpecialistResult:
    specialist: str
    subtask: str
    output: str
    key_claims: str
    misrouted: bool = False
    corrected_specialist: str | None = None


@dataclass
class OrchestratorResult:
    subtasks: list = field(default_factory=list)
    specialist_results: list = field(default_factory=list)
    final_answer: str = ""


async def _validate_routing(specialist: str, subtask: str) -> tuple[bool, str | None]:
    raw = await call_llm(
        system=CLASSIFY_VALIDATE_SYSTEM, user=f"Specialist domain: {specialist}\nSubtask: {subtask}",
        temperature=0.0, max_tokens=100,
    )
    try:
        data = json.loads(raw)
        return bool(data.get("correctly_routed", True)), data.get("correct_specialist_if_not")
    except json.JSONDecodeError:
        return True, None


async def run_orchestrator_specialist(task: str, validate_routing: bool = True) -> OrchestratorResult:
    raw_plan = await call_llm(system=SPLIT_SYSTEM, user=task, temperature=0.0, max_tokens=800)
    try:
        subtasks = json.loads(raw_plan)
    except json.JSONDecodeError:
        subtasks = [{"specialist": "general", "subtask": task}]

    results = []
    for st in subtasks:
        specialist, subtask_text = st["specialist"], st["subtask"]

        misrouted, corrected = False, None
        if validate_routing:
            correctly_routed, corrected = await _validate_routing(specialist, subtask_text)
            misrouted = not correctly_routed
            if misrouted and corrected:
                specialist = corrected  # re-route before dispatching

        output = await call_llm(
            system=SPECIALIST_SYSTEM_TEMPLATE.format(domain=specialist), user=subtask_text,
            temperature=0.2, max_tokens=500,
        )
        key_claims = await call_llm(system=EXTRACT_CLAIMS_SYSTEM, user=output, temperature=0.0, max_tokens=200)

        results.append(SpecialistResult(
            specialist=specialist, subtask=subtask_text, output=output, key_claims=key_claims,
            misrouted=misrouted, corrected_specialist=corrected,
        ))

    # --- Assembly: synthesize from KEY CLAIMS only, not full specialist
    # outputs - this is what avoids context overflow at the final step. ---
    claims_bundle = "\n\n".join(f"[{r.specialist}]\n{r.key_claims}" for r in results)
    final_answer = await call_llm(
        system=SYNTHESIZE_SYSTEM, user=f"Original task: {task}\n\nSpecialist key claims:\n{claims_bundle}",
        temperature=0.2, max_tokens=800,
    )

    return OrchestratorResult(subtasks=subtasks, specialist_results=results, final_answer=final_answer)
