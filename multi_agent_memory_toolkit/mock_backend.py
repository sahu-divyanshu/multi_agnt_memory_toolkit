"""
Fake Gemini responses/embeddings for offline testing - same philosophy as
the Lecture 1-3 projects: deterministic, keyword-sniffed against the system
prompt, proves the PLUMBING works without spending quota or needing a key.
Real reasoning quality needs a real key. Branches are added below as each
module is built, each one referencing exactly which module/prompt it mocks.
"""
import hashlib
import json
import random


def fake_embedding(text: str, dim: int) -> list[float]:
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % (2**32)
    rng = random.Random(seed)
    vec = [rng.uniform(-1, 1) for _ in range(dim)]
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm else vec


def fake_generation(system: str, user: str) -> str:
    # Normalize whitespace (collapse newlines/multiple spaces) so a prompt
    # that happens to line-wrap across a phrase we're matching on doesn't
    # silently break detection - caught exactly this bug while testing
    # VectorMemory's relevance judge below.
    s = " ".join(system.lower().split())
    u = " ".join(user.lower().split())

    # === appendix.py ===
    if "deciding whether a subtask exceeds the capabilities" in s:
        needs_new = "kubernetes" in u or "quantum" in u
        return json.dumps({"needs_new_agent": needs_new,
                             "reason": "mock spawn decision based on domain mismatch" if needs_new else "existing specialists suffice",
                             "new_agent_domain": "kubernetes-specialist" if needs_new else None})

    # === incident_system/pipeline.py ===
    if "you are an incident triage agent" in s:
        if "checkout-service" in u:
            return json.dumps({
                "root_cause": "Connection pool exhaustion following deploy #4821 (max_connections reduced 50->20)",
                "confidence": 0.9, "recommended_action": "Revert connection pool config from deploy #4821",
                "no_action_reason": None,
            })
        return json.dumps({
            "root_cause": "Inconclusive - metrics within normal range, no clear anomaly",
            "confidence": 0.2, "recommended_action": None,
            "no_action_reason": "insufficient signal to determine root cause",
        })

    # === patterns/mixture_of_agents.py ===
    if s.startswith("you are answering as a"):
        return f"Mock proposal from perspective in system prompt, for local testing."
    if "you are aggregating independent answers to the same task" in s:
        return "Mock aggregated final answer synthesizing all proposals for local testing."

    # === patterns/critic_refiner.py ===
    if s == "you complete the given task to the best of your ability.":
        return "Mock draft v1 output for local testing."
    if "you are a critic. evaluate the given output" in s:
        if "draft v1" in u:
            return json.dumps({"meets_standard": False, "score": 0.5,
                                 "feedback": "The mock output does not address edge case X - add handling for it."})
        return json.dumps({"meets_standard": True, "score": 0.9, "feedback": ""})
    if "you previously produced an output that a critic reviewed" in s:
        return "Mock draft v2 output (revised per feedback) for local testing."

    # === patterns/orchestrator_specialist.py ===
    if "you are an orchestrator. split the given task" in s:
        return json.dumps([
            {"specialist": "payments", "subtask": "Investigate the payments-related aspect of the task."},
            {"specialist": "accounts", "subtask": "Investigate the account-related aspect of the task."},
        ])
    if "validating whether a subtask was routed" in s:
        return json.dumps({"correctly_routed": True, "correct_specialist_if_not": None})
    if s.startswith("you are a specialist in:"):
        return f"Mock specialist output addressing: {u[:80]}"
    if "extract the key factual claims" in s:
        return "- Mock key claim 1\n- Mock key claim 2"
    if "assembling specialist outputs into" in s:
        return "Mock synthesized final answer combining all specialist claims for local testing."

    # === write_strategy.py ===
    if "decide whether a piece of agent state is worth persisting" in s:
        return json.dumps({"should_persist": "filler" not in u and "small talk" not in u,
                             "reasoning": "mock persistence judgment"})

    # === compression.py hierarchical extraction ===
    if "memory extraction agent" in s:
        return json.dumps([
            {"summary": "User set rate limit to 100 req/min for customer 42.", "entities": ["customer 42"],
             "decisions": ["rate limit = 100 req/min"], "open_items": [], "importance": 1.0,
             "tags": ["rate-limit"], "timestamp_hint": None},
            {"summary": "Discussed general weather, no decision made.", "entities": [], "decisions": [],
             "open_items": [], "importance": 0.1, "tags": ["filler"], "timestamp_hint": None},
        ])

    # === budgeting.py / compression.py rolling summarization ===
    if "summarizing an agent conversation for memory compression" in s:
        return ("DECISIONS: [Mock decision extracted from conversation]\n"
                 "OPEN_ITEMS: [Mock open item]\n"
                 "KEY_FACTS: [Mock key fact]\n"
                 "NARRATIVE: Mock narrative summary of the compressed turns for local testing.")

    # === memory_architectures.py ===
    if "judge whether the following candidate memory" in s:
        return json.dumps({"relevant": "false positive" not in u, "reasoning": "mock relevance judgment"})

    return "Mock generated text for local testing purposes."
