"""
Simulates a batch of incoming alerts through the full pipeline, deliberately
including a duplicate (to exercise dedup) and two alerts targeting the same
service (to exercise the infra lock from Key Highlight #3).
"""
import json

from ..llm_client import call_llm
from .models import Alert
from .pipeline import DedupStore, InfraLock, process_alert
from .tools import RunbookIndex

CRITIC_CONFIDENCE_BOOST_SYSTEM = """You are a critic agent for incident triage,
with access to source code (simulated here). Given a low-confidence triage,
try to find additional evidence that increases or decreases confidence.
Return ONLY valid JSON: {"revised_confidence": 0.0-1.0, "additional_evidence": "<finding>"}"""


async def critic_pass(outcome) -> dict:
    """Section 10's Phase 2 background critic loop - reusing the
    Critic-Refiner pattern's spirit (Section 7), applied here to keep
    trying to gain MORE confidence on an already-escalated triage, running
    after the main path rather than blocking it."""
    if outcome.triage is None:
        return {"revised_confidence": None, "additional_evidence": None}
    raw = await call_llm(
        system=CRITIC_CONFIDENCE_BOOST_SYSTEM,
        user=f"Original triage: {outcome.triage.root_cause} (confidence {outcome.triage.confidence})",
        temperature=0.0, max_tokens=150,
    )
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"revised_confidence": outcome.triage.confidence, "additional_evidence": "critic pass inconclusive"}


async def execute_with_approval(outcome, human_approved: bool) -> str:
    """The explicit, SEPARATE opt-in extension from 'If you want AI to even
    execute...' - the base pipeline (process_alert) only ever recommends.
    This function is where actual execution would happen, and it hard-requires
    human_approved=True first - matching Key Highlight #1 (irreversible
    actions) and the Lecture 3 HITL pattern this deliberately echoes."""
    if not outcome.action_taken or outcome.escalated:
        return "nothing to execute"
    if not human_approved:
        return "BLOCKED: execution requires human approval (irreversible action) - not granted"
    return f"EXECUTED (simulated): {outcome.triage.recommended_action}"


async def run_demo_batch():
    dedup = DedupStore()
    lock = InfraLock()
    runbook_index = RunbookIndex()

    alerts = [
        Alert(service="checkout-service", condition="high-error-rate", priority="P1",
              raw_message="checkout-service error rate spike"),
        Alert(service="checkout-service", condition="high-error-rate", priority="P1",
              raw_message="checkout-service error rate spike (duplicate report)"),  # -> dedup
        Alert(service="checkout-service", condition="connection-pool-exhaustion", priority="P1",
              raw_message="checkout-service connection pool alarm"),  # different condition, SAME service -> lock conflict
        Alert(service="auth-service", condition="latency-spike", priority="P2",
              raw_message="auth-service p99 latency elevated"),  # -> low confidence -> escalate
    ]

    outcomes = []
    for alert in alerts:
        outcome = await process_alert(alert, dedup, lock, runbook_index)
        outcomes.append(outcome)

    return outcomes
