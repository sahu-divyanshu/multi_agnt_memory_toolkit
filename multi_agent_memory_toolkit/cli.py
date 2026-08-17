import argparse
import asyncio
import logging

from .appendix import Blackboard, evaluate_spawn_need
from .budgeting import BudgetedMemory
from .compression import current_retention_score, extract_episodes, should_forget
from .incident_system.main import execute_with_approval, run_demo_batch
from .memory_architectures import EpisodicMemory, ExternalKVMemory, VectorMemory
from .patterns.critic_refiner import run_critic_refiner
from .patterns.deadlock import HandoffStep, run_handoff_pipeline
from .patterns.mixture_of_agents import run_mixture_of_agents
from .patterns.orchestrator_specialist import run_orchestrator_specialist
from .write_strategy import WriteGatedMemory


async def cmd_memory_demo(_args):
    kv = ExternalKVMemory()
    kv.write("user-123-preference", "dark mode", task_id="t1", agent_id="a1")
    print("KV exact match:", kv.read("user-123-preference"))
    print("KV miss:", kv.read("user-999-preference"))

    vm = VectorMemory()
    await vm.write("The rate limit for customer 42 was set to 100 req/min.")
    await vm.write("false positive: unrelated fact about weather.")
    results = await vm.search("what is the rate limit", top_k=2)
    print("Vector search (verified only):", [r["text"][:50] for r in results])

    em = EpisodicMemory()
    em.add("e1", "Alert fired for service X")
    em.add("e2", "Triage identified root cause", caused_by="e1")
    em.add("e3", "Remediation applied", caused_by="e2")
    print("Causal chain:", [e.summary for e in em.causal_chain("e3")])


async def cmd_budget_demo(args):
    bm = BudgetedMemory(budget=args.budget)
    for i in range(20):
        await bm.add_turn(f"Turn {i}: some agent reasoning text that takes up real space here.",
                            strategy=args.strategy)
    print(f"strategy={args.strategy} final_turns={len(bm.memory.turns)} "
          f"evicted={bm.evicted_count} summarized={bm.summarized_count} externalized={len(bm.externalized)}")


async def cmd_compression_demo(_args):
    episodes = await extract_episodes(["mock conversation turn"])
    print(f"extracted {len(episodes)} episode(s) above importance threshold:")
    for e in episodes:
        print(f"  {e.summary} (importance={e.importance})")
        print(f"    retention score now: {round(current_retention_score(e), 3)} | should_forget: {should_forget(e)}")


async def cmd_write_strategy_demo(_args):
    wgm = WriteGatedMemory()
    wgm.stage("policy-1", "value", description="Rate limit policy decision for customer 42")
    print("real decision confirmed:", await wgm.confirm("policy-1"))
    wgm.stage("filler-1", "value", description="small talk filler with no decision")
    print("filler confirmed (expect False):", await wgm.confirm("filler-1"), "| rejected:", wgm.rejected_count)


async def cmd_orchestrator_demo(args):
    result = await run_orchestrator_specialist(args.task)
    for r in result.specialist_results:
        print(f"  [{r.specialist}] misrouted={r.misrouted}")
    print("final:", result.final_answer)


async def cmd_critic_refiner_demo(args):
    result = await run_critic_refiner(args.task, quality_threshold=args.threshold)
    print(f"converged={result.converged} iterations={len(result.iterations)}")
    for it in result.iterations:
        print(f"  iter {it.iteration}: score={it.score} feedback={it.feedback[:60]}")
    print("final:", result.final_output)


async def cmd_mixture_demo(args):
    result = await run_mixture_of_agents(args.task)
    print(f"total_llm_calls={result.total_llm_calls}")
    for p in result.proposals:
        print(f"  [{p['persona']}] {p['answer'][:60]}")
    print("final:", result.final_answer)


async def cmd_deadlock_demo(_args):
    def refund_agent(history):
        return HandoffStep(agent="refund", action="waiting on shipping fault confirmation", converged=False)

    def shipping_agent(history):
        return HandoffStep(agent="shipping", action="waiting on refund approval confirmation", converged=False)

    result = run_handoff_pipeline({"refund": refund_agent, "shipping": shipping_agent}, "refund", 6, None)
    print(f"without supervisor: outcome={result.outcome} steps={len(result.steps)}")

    def supervisor(history):
        return "Supervisor override: approving refund based on evidence." if len(history) >= 4 else None

    result2 = run_handoff_pipeline({"refund": refund_agent, "shipping": shipping_agent}, "refund", 6, supervisor)
    print(f"with supervisor: outcome={result2.outcome} decision={result2.final_decision}")


async def cmd_appendix_demo(_args):
    d = await evaluate_spawn_need("Debug a Kubernetes networking issue", ["payments", "accounts"])
    print("spawn decision:", d)

    bb = Blackboard()
    bb.write("agent1", "finding: error rate spiked at 14:32")
    bb.acquire_lock("agent2")
    print("blocked write while locked:", bb.write("agent1", "conflicting write") is None)
    print("relevant entries:", [e.content for e in bb.relevant_entries("spike")])


async def cmd_incident_demo(_args):
    outcomes = await run_demo_batch()
    for i, o in enumerate(outcomes):
        print(f"Alert {i} ({o.alert.service}/{o.alert.condition}): escalated={o.escalated} "
              f"reason={o.escalation_reason} action={o.action_taken}")
    print()
    print("execute without approval:", await execute_with_approval(outcomes[0], human_approved=False))
    print("execute with approval:   ", await execute_with_approval(outcomes[0], human_approved=True))


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Memory Toolkit - Lecture 4 concepts, end to end.")
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("memory-demo", help="Section 1: four memory architectures").set_defaults(fn=cmd_memory_demo)

    p = sub.add_parser("budget-demo", help="Section 2: working memory budgeting")
    p.add_argument("--strategy", choices=["evict", "summarize", "externalize"], default="summarize")
    p.add_argument("--budget", type=int, default=200)
    p.set_defaults(fn=cmd_budget_demo)

    sub.add_parser("compression-demo", help="Section 3: extraction + importance decay").set_defaults(fn=cmd_compression_demo)
    sub.add_parser("write-strategy-demo", help="Section 4: write gating").set_defaults(fn=cmd_write_strategy_demo)

    p = sub.add_parser("orchestrator-demo", help="Section 6: Orchestrator-Specialist")
    p.add_argument("--task", default="Investigate a customer complaint about a failed payment and locked account.")
    p.set_defaults(fn=cmd_orchestrator_demo)

    p = sub.add_parser("critic-refiner-demo", help="Section 7: Critic-Refiner")
    p.add_argument("--task", default="Write a function to merge overlapping intervals.")
    p.add_argument("--threshold", type=float, default=0.8)
    p.set_defaults(fn=cmd_critic_refiner_demo)

    p = sub.add_parser("mixture-demo", help="Section 8: Mixture of Agents")
    p.add_argument("--task", default="Should we deploy this change on a Friday?")
    p.set_defaults(fn=cmd_mixture_demo)

    sub.add_parser("deadlock-demo", help="Section 9: deadlock + 3 defenses").set_defaults(fn=cmd_deadlock_demo)
    sub.add_parser("appendix-demo", help="Appendix: dynamic spawning + blackboard").set_defaults(fn=cmd_appendix_demo)
    sub.add_parser("incident-demo", help="Section 10: the full case study").set_defaults(fn=cmd_incident_demo)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                         format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(args.fn(args))


if __name__ == "__main__":
    main()
