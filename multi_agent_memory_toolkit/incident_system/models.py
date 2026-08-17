"""Data shapes for the incident auto-remediation case study (Section 10)."""
import hashlib
import time
from dataclasses import dataclass, field


@dataclass
class Alert:
    service: str
    condition: str
    priority: str  # "P1" | "P2" | "P3"
    raw_message: str
    received_at: float = field(default_factory=time.time)

    def dedup_hash(self) -> str:
        """Section 10's architecture: Redis dedup keyed on a hash of
        service + condition, so the same underlying problem reported
        multiple times doesn't spawn multiple independent triages."""
        return hashlib.sha256(f"{self.service}:{self.condition}".encode()).hexdigest()[:16]


@dataclass
class TriageResult:
    root_cause: str
    confidence: float
    supporting_evidence: list
    runbook_refs: list
    recommended_action: str | None
    no_action_reason: str | None = None


@dataclass
class IncidentOutcome:
    alert: Alert
    triage: TriageResult | None
    action_taken: str | None
    escalated: bool
    escalation_reason: str | None
    llm_calls_used: int
