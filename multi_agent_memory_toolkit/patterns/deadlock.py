"""
Section 9: A -> B -> A handoff cycles can deadlock a pipeline even when
each individual handoff rule looks reasonable in isolation - the notes'
own refund/shipping example. Three defenses, all implemented as real,
testable control flow rather than just documentation: a max iteration
count, explicit convergence criteria, and a supervisor with final
authority to break the cycle.
"""
from dataclasses import dataclass, field
from typing import Callable

from .. import config


@dataclass
class HandoffStep:
    agent: str
    action: str
    converged: bool = False


@dataclass
class HandoffResult:
    steps: list = field(default_factory=list)
    outcome: str = ""  # "converged" | "max_iterations_hit" | "supervisor_decided"
    final_decision: str | None = None


def run_handoff_pipeline(
    agents: dict,
    start_agent: str,
    max_iterations: int | None = None,
    supervisor: Callable | None = None,
) -> HandoffResult:
    """
    agents: {agent_name: fn(history) -> HandoffStep}. Each agent function
    decides its own action AND whether it believes the pipeline has
    converged (HandoffStep.converged) - this is Section 9's "explicit
    convergence criteria" defense, made structurally mandatory rather than
    optional, since a HandoffStep without an explicit converged value
    defaults to False (never silently "done").

    supervisor: optional fn(history) -> str | None. Checked every
    iteration; if it returns a non-None string, that's treated as the
    final authoritative decision, breaking the loop immediately regardless
    of what the agents themselves think - Section 9's third defense.
    """
    max_iterations = max_iterations or config.MAX_HANDOFF_ITERATIONS
    history: list = []
    current_agent = start_agent

    for i in range(max_iterations):
        # --- Defense 3: supervisor has final authority, checked every step ---
        if supervisor is not None:
            decision = supervisor(history)
            if decision is not None:
                return HandoffResult(steps=history, outcome="supervisor_decided", final_decision=decision)

        step = agents[current_agent](history)
        history.append(step)

        # --- Defense 2: explicit convergence criteria, not implicit "feels done" ---
        if step.converged:
            return HandoffResult(steps=history, outcome="converged", final_decision=step.action)

        # naive alternation for this demo's 2-agent cycle; a real pipeline
        # would look at step.action to route to whichever agent is next
        current_agent = [a for a in agents if a != current_agent][0]

    # --- Defense 1: max iteration count - the hard ceiling that fires
    # when defenses 2 and 3 both failed to produce a resolution ---
    return HandoffResult(steps=history, outcome="max_iterations_hit", final_decision=None)
