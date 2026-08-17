"""
Section 10's read path, implemented: dedup -> gather evidence in parallel
(tool isolation) -> triage with a confidence gate -> conflicting-action
lock -> recommend (never auto-execute in the base design - see Key
Highlight #1: remediation actions can be irreversible, and the notes'
own "augment, not replace" framing). Actual execution is a separate,
explicitly-opt-in extension in main.py's `execute_with_approval`.
"""
import asyncio
import json
import time
from dataclasses import dataclass, field

from ..llm_client import call_llm
from .models import Alert, IncidentOutcome, TriageResult
from .tools import RunbookIndex, query_deployment_history, query_feature_flags, query_logs, query_metrics

TRIAGE_SYSTEM = """You are an incident triage agent. Given metrics, logs,
deployment history, feature flag state, and relevant runbooks for a service
experiencing an alert, determine the root cause. Return ONLY valid JSON:
{
  "root_cause": "<specific root cause>",
  "confidence": 0.0-1.0,
  "recommended_action": "<specific remediation action, or null if none>",
  "no_action_reason": "<why no action is warranted, or null>"
}
If the evidence is inconclusive or contradictory, use a LOW confidence score
rather than guessing - a wrong high-confidence triage is worse than an
honest low-confidence one that gets escalated to a human."""

ESCALATION_CONFIDENCE_THRESHOLD = 0.6


@dataclass
class DedupStore:
    """Section 10's Redis dedup, keyed on hash(service + condition)."""
    _seen: dict = field(default_factory=dict)  # hash -> first_seen_at

    def is_duplicate(self, alert: Alert) -> bool:
        h = alert.dedup_hash()
        if h in self._seen:
            return True
        self._seen[h] = time.time()
        return False


@dataclass
class InfraLock:
    """Key Highlight #3: conflicting actions on the same infra from two
    different agents/issues. A real lock, not just a comment - a second
    incident trying to act on a service already locked gets blocked."""
    _locked: dict = field(default_factory=dict)  # service -> incident description holding the lock

    def try_acquire(self, service: str, holder: str) -> bool:
        if service in self._locked:
            return False
        self._locked[service] = holder
        return True

    def release(self, service: str) -> None:
        self._locked.pop(service, None)


async def gather_evidence(service: str, runbook_index: RunbookIndex, condition: str) -> dict:
    """Tool isolation: metrics/logs/deploys/flags/runbooks all fetched
    independently and in parallel - this is the Orchestrator-Specialist
    pattern's 'scope tools narrowly' idea, applied at the tool-call level
    within a single triage rather than across separate specialist agents."""
    metrics, logs, deploys, flags, runbooks = await asyncio.gather(
        query_metrics(service), query_logs(service), query_deployment_history(service),
        query_feature_flags(service), runbook_index.search(condition, top_k=2),
    )
    return {"metrics": metrics, "logs": logs, "deploys": deploys, "flags": flags, "runbooks": runbooks}


async def triage_alert(alert: Alert, runbook_index: RunbookIndex) -> TriageResult:
    evidence = await gather_evidence(alert.service, runbook_index, alert.condition)
    runbook_texts = [r["text"] for r in evidence["runbooks"]]

    prompt = (
        f"Service: {alert.service}\nCondition: {alert.condition}\nPriority: {alert.priority}\n\n"
        f"Metrics: {evidence['metrics']}\nLogs: {evidence['logs']}\nRecent deploys: {evidence['deploys']}\n"
        f"Feature flags: {evidence['flags']}\nRelevant runbooks:\n" + "\n".join(runbook_texts)
    )
    raw = await call_llm(system=TRIAGE_SYSTEM, user=prompt, temperature=0.0, max_tokens=400)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"root_cause": "unknown - triage response unparseable", "confidence": 0.0,
                 "recommended_action": None, "no_action_reason": "triage failed to produce valid output"}

    return TriageResult(
        root_cause=data.get("root_cause", "unknown"), confidence=float(data.get("confidence", 0.0)),
        supporting_evidence=[evidence["metrics"], evidence["logs"]], runbook_refs=runbook_texts,
        recommended_action=data.get("recommended_action"), no_action_reason=data.get("no_action_reason"),
    )


async def process_alert(alert: Alert, dedup: DedupStore, lock: InfraLock, runbook_index: RunbookIndex) -> IncidentOutcome:
    if dedup.is_duplicate(alert):
        return IncidentOutcome(alert=alert, triage=None, action_taken=None, escalated=False,
                                 escalation_reason="duplicate_of_existing_incident", llm_calls_used=0)

    triage = await triage_alert(alert, runbook_index)
    llm_calls = 2  # triage call + the vector-memory relevance judge call inside runbook search (approx)

    if triage.confidence < ESCALATION_CONFIDENCE_THRESHOLD:
        return IncidentOutcome(alert=alert, triage=triage, action_taken=None, escalated=True,
                                 escalation_reason="low_triage_confidence", llm_calls_used=llm_calls)

    if triage.recommended_action is None:
        return IncidentOutcome(alert=alert, triage=triage, action_taken=None, escalated=False,
                                 escalation_reason=None, llm_calls_used=llm_calls)

    # Key Highlight #3: don't let two incidents act on the same service at once.
    if not lock.try_acquire(alert.service, holder=alert.condition):
        return IncidentOutcome(alert=alert, triage=triage, action_taken=None, escalated=True,
                                 escalation_reason="infra_lock_conflict - another incident is already acting on this service",
                                 llm_calls_used=llm_calls)

    # Base design: augment, not replace. RECOMMEND the action; never
    # auto-execute here (Key Highlight #1: actions can be irreversible).
    # See main.py's execute_with_approval for the explicit, separate,
    # opt-in execution extension.
    return IncidentOutcome(alert=alert, triage=triage, action_taken=f"RECOMMENDED (not executed): {triage.recommended_action}",
                             escalated=False, escalation_reason=None, llm_calls_used=llm_calls)
