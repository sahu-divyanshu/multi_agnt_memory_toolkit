"""
The tool isolation from Lecture 4's Orchestrator-Specialist section (metrics
/ logs / source code scoped separately) applied here as the executor's
toolset. Fake data - this is about the triage LOOP and its safety gates,
not a real observability integration.
"""
from ..memory_architectures import VectorMemory

_FAKE_METRICS = {
    "checkout-service": "error_rate=12.4% (baseline 0.3%), p99_latency=4200ms (baseline 180ms)",
    "auth-service": "error_rate=0.2% (baseline 0.3%), p99_latency=190ms (baseline 180ms)",
}

_FAKE_LOGS = {
    "checkout-service": "ERROR: connection pool exhausted, max_connections=20 reached at 14:32:01 UTC. "
                          "ERROR: connection pool exhausted (x847 in last 5 min).",
    "auth-service": "INFO: normal request volume, no errors in last 5 min.",
}

_FAKE_DEPLOYS = {
    "checkout-service": "deploy #4821 at 14:28 UTC - changed DB connection pool config (max_connections 50->20)",
    "auth-service": "no deploys in last 24h",
}

_FAKE_FLAGS = {
    "checkout-service": {"new-payment-flow": "enabled (100%)", "extended-timeout": "disabled"},
}


async def query_metrics(service: str) -> str:
    return _FAKE_METRICS.get(service, f"no metrics data for '{service}'")


async def query_logs(service: str) -> str:
    return _FAKE_LOGS.get(service, f"no log data for '{service}'")


async def query_deployment_history(service: str) -> str:
    return _FAKE_DEPLOYS.get(service, f"no deployment history for '{service}'")


async def query_feature_flags(service: str) -> str:
    flags = _FAKE_FLAGS.get(service)
    return str(flags) if flags else f"no feature flags tracked for '{service}'"


class RunbookIndex:
    """The vector-searchable runbook store from the architecture diagram -
    built on VectorMemory (Section 1.3), including the same top-K
    verification discipline: a retrieved runbook isn't trusted just because
    it scored well, it gets checked against the actual query first."""

    def __init__(self):
        self._store = VectorMemory()
        self._seeded = False

    async def seed_default_runbooks(self) -> None:
        if self._seeded:
            return
        runbooks = [
            "Runbook: Connection pool exhaustion. If error logs show 'connection pool exhausted' and a "
            "recent deploy changed max_connections, the standard remediation is reverting the connection "
            "pool config change or restarting affected pods to clear stuck connections.",
            "Runbook: Auth service latency spikes. If auth-service p99 latency exceeds 500ms with no "
            "recent deploy, check downstream identity provider status before taking any local action.",
            "Runbook: Unrelated - office wifi troubleshooting steps for the Bangalore office.",
        ]
        for r in runbooks:
            await self._store.write(r)
        self._seeded = True

    async def search(self, query: str, top_k: int = 2):
        await self.seed_default_runbooks()
        return await self._store.search(query, top_k=top_k, verify_with_agent=True)
