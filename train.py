#!/usr/bin/env python3
"""
Offline training in the simulator, then a fair before/after evaluation.

    python3 train.py                       # 150 episodes -> knowledge.db
    python3 train.py --episodes 200 --out knowledge.db
    python3 train.py --eval-only --out knowledge.db

Each episode is one shift: needs for N good units in total (a first batch,
then small orders arriving over time) on a fleet with realistic
faults (a flaky robot, a QC station that sometimes hangs, a conveyor that
drifts). The knowledge base persists between episodes, so the agent carries
what it learned into the next shift, and into production if you copy
knowledge.db to the agent host.

The evaluation runs the same seeds twice in production mode (low
exploration): once with no knowledge, once with the trained knowledge.
"""

import argparse
import logging
import statistics

from central_agent.knowledge import KnowledgeBase
from central_agent.simulator import Simulator, load_fleet


def episode(fleet, kb, seed, units, explore=True, exploration_cap=None):
    """One shift: a first batch of needs, then small orders arriving over time."""
    sim = Simulator(fleet, seed=seed, conveyor=True)
    agent = sim.make_agent(kb=kb, explore=explore, exploration_cap=exploration_cap)
    first = max(1, units // 3)
    sim.say_at(0.0, f"make {first} ABCD, rejects to waste_area")
    left, t = units - first, 0.0
    while left > 0:
        t += 90.0
        n = min(2, left)
        sim.say_at(t, f"make {n} ABCD")
        left -= n
    sim.run(until=50000)
    agent.save()
    m = agent.metrics
    cycles = [j.finished_at - j.created_at for j in agent.jobs.values() if j.finished_at]
    return {
        "makespan": sim.t,
        "cycle": statistics.mean(cycles) if cycles else 0.0,
        "done": all(g.status == "done" for g in agent.goals.values()),
        "escalations": m["escalations"],
        "incidents": m["incidents"],
        "aborted": m["jobs_aborted"],
        "conveyor_ng": sim.conveyor_ng / max(sim.conveyor_total, 1),
        "agent": agent,
    }


def evaluate(fleet, trained_kb, seeds, units):
    """Each evaluation shift starts from the same knowledge (none, or the
    trained file) in memory, so shifts don't learn from each other and the
    file is left untouched."""
    rows = []
    for s in seeds:
        kb = KnowledgeBase(":memory:")
        if trained_kb is not None:
            for ns in ("skills", "recovery", "conveyor"):
                data = trained_kb.load(ns)
                if data:
                    kb.save(ns, data)
        rows.append(episode(fleet, kb, s, units, exploration_cap=0.05))
    return rows


def summarise(name, rows):
    def avg(k):
        return statistics.mean(float(r[k]) for r in rows)
    print(f"{name:<14} unit cycle {avg('cycle'):5.1f}s   incidents {avg('incidents'):5.2f}   escalations {avg('escalations'):4.2f}   "
          f"units lost {avg('aborted'):4.2f}   "
          f"conveyor NG {avg('conveyor_ng'):5.1%}   goals met {avg('done'):4.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet", default="fleet.json")
    ap.add_argument("--out", default="knowledge.db")
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--units", type=int, default=30)
    ap.add_argument("--eval-seeds", type=int, default=30)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.ERROR)

    fleet = load_fleet(args.fleet)
    if not args.eval_only:
        kb = KnowledgeBase(args.out)
        for ep in range(args.episodes):
            r = episode(fleet, kb, seed=1000 + ep, units=args.units)
            if ep % 10 == 0 or ep == args.episodes - 1:
                print(f"episode {ep:4d}: unit cycle {r['cycle']:5.1f}s  escalations {r['escalations']}  "
                      f"incidents {r['incidents']}  conveyor NG {r['conveyor_ng']:.1%}")
        kb.close()

    seeds = [9000 + i for i in range(args.eval_seeds)]
    print("\nEvaluation on unseen shifts, production exploration (5%):")
    summarise("no knowledge", evaluate(fleet, None, seeds, args.units))
    trained = evaluate(fleet, KnowledgeBase(args.out), seeds, args.units)
    summarise("trained", trained)

    agent = trained[-1]["agent"]
    print("\nLearned robot reliability (success probability):")
    for rid, caps in agent.robot_knowledge().items():
        print(f"  {rid:<9} " + "  ".join(f"{c}={p:.2f}" for c, p in caps.items()))
    print("\nLearned recovery policy (most visited situations):")
    q, n = agent.recovery.learner.q, agent.recovery.learner.n
    for state in sorted(n, key=lambda s: -sum(n[s].values()))[:8]:
        best = max(q[state], key=q[state].get)
        print(f"  {state:<62} -> {best}")
    print("\nLearned conveyor policy (most visited situations; ng/inv buckets 0-3 = <5%, <15%, <30%, more):")
    cq, cn = agent.conveyor.learner.q, agent.conveyor.learner.n
    for state in sorted(cn, key=lambda s: -sum(cn[s].values()))[:8]:
        print(f"  {state:<20} -> {max(cq[state], key=cq[state].get)}")


if __name__ == "__main__":
    main()
