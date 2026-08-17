"""
Section 7: causal, not parallel - a critic evaluates the primary agent's
output and gives ACTIONABLE feedback (specific location + suggested fix),
not vague "this is wrong." The primary then iterates until a quality
threshold is met or iterations run out.
"""
import json
from dataclasses import dataclass, field

from ..llm_client import call_llm

PRIMARY_SYSTEM = """You complete the given task to the best of your ability."""

CRITIC_SYSTEM = """You are a critic. Evaluate the given output against the
original task. Give ACTIONABLE feedback only - the notes' own example of BAD
feedback is "this is wrong, please try again"; GOOD feedback names the
specific location of the error and a suggested direction to fix it, e.g.
"the third function does not handle the empty-list edge case - add a guard
clause." Return ONLY valid JSON:
{"meets_standard": true or false, "score": 0.0-1.0, "feedback": "<specific, actionable feedback, or empty if it meets the standard>"}"""

REFINE_SYSTEM = """You previously produced an output that a critic reviewed.
Revise your output to address the critic's specific feedback. Do not
regress on anything the critic did NOT flag as a problem."""


@dataclass
class CriticRefinerIteration:
    iteration: int
    output: str
    meets_standard: bool
    score: float
    feedback: str


@dataclass
class CriticRefinerResult:
    final_output: str
    converged: bool
    iterations: list = field(default_factory=list)


async def run_critic_refiner(task: str, quality_threshold: float = 0.8, max_iterations: int = 4) -> CriticRefinerResult:
    output = await call_llm(system=PRIMARY_SYSTEM, user=task, temperature=0.3, max_tokens=600)
    iterations = []

    for i in range(max_iterations):
        raw = await call_llm(
            system=CRITIC_SYSTEM, user=f"Original task: {task}\n\nOutput to evaluate:\n{output}",
            temperature=0.0, max_tokens=300,
        )
        try:
            verdict = json.loads(raw)
        except json.JSONDecodeError:
            verdict = {"meets_standard": False, "score": 0.0, "feedback": "could not parse critic response"}

        meets_standard = bool(verdict.get("meets_standard", False))
        score = float(verdict.get("score", 0.0))
        feedback = str(verdict.get("feedback", ""))
        iterations.append(CriticRefinerIteration(iteration=i, output=output, meets_standard=meets_standard,
                                                    score=score, feedback=feedback))

        if meets_standard or score >= quality_threshold:
            return CriticRefinerResult(final_output=output, converged=True, iterations=iterations)

        output = await call_llm(
            system=REFINE_SYSTEM, user=f"Task: {task}\n\nPrevious output:\n{output}\n\nCritic feedback:\n{feedback}",
            temperature=0.3, max_tokens=600,
        )

    return CriticRefinerResult(final_output=output, converged=False, iterations=iterations)
