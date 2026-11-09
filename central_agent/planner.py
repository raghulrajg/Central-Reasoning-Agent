"""
Planner: turns a Goal into jobs, and decides which goal gets capacity next.

A Goal of N good units becomes a stream of Jobs, one per physical unit. Each
job is the same plan the Task-Scheduler-Agent used, so robots see identical
payloads:

    navigate(source) -> pick -> navigate(qc) -> quality_check
        -> success: navigate(success_dest) -> place
        -> fail:    navigate(fail_dest)    -> place

Jobs are released one at a time as carriers free up, rather than all at once,
so the agent can keep re-prioritising: when an urgent goal arrives it gets the
next free robot even if a large normal-priority goal is still running.
"""

from __future__ import annotations

import itertools
from typing import List, Optional

from .learning import DEFAULT_DURATION_S, RobotSkillModel
from .models import Goal, Job, Step

_job_counter = itertools.count(1)


def build_job(goal: Goal, now: float) -> Job:
    job_id = f"{goal.goal_id}-j{next(_job_counter)}"
    job = Job(job_id=job_id, goal_id=goal.goal_id, priority=goal.priority, created_at=now)

    def add(n, action, zone, requires, group="carrier", depends=None, branch=None,
            releases=False, manip=None):
        job.add(Step(
            step_id=f"{job_id}-{n}", job_id=job_id, action=action, target=goal.product,
            zone=zone, requires=requires, group=group, depends_on=depends, branch=branch,
            releases_robot=releases, require_manipulator=manip,
        ))
        return f"{job_id}-{n}"

    s1 = add("1", "navigate", goal.source, "navigate")
    s2 = add("2", "pick", goal.source, "pick", depends=s1, manip=True)
    s3 = add("3", "navigate", goal.qc_zone, "navigate", depends=s2)
    s4 = add("4", "quality_check", goal.qc_zone, "quality_check", group="inspector",
             depends=s3, releases=True)
    for branch, dest in (("success", goal.success_dest), ("fail", goal.fail_dest)):
        nav = add(f"nav-{branch}", "navigate", dest, "navigate", depends=s4, branch=branch)
        add(f"place-{branch}", "place", dest, "place", depends=nav, branch=branch,
            releases=True, manip=True)
    return job


def goal_order(goals: List[Goal], now: float) -> List[Goal]:
    """Who gets the next free carrier: highest priority first, then the
    goal whose deadline is closest (earliest-deadline-first), then oldest."""
    def key(g: Goal):
        dl = g.deadline if g.deadline is not None else float("inf")
        return (-g.priority, dl, g.created_at)
    return sorted(goals, key=key)


def needs_more_units(goal: Goal) -> bool:
    if goal.status != "active":
        return False
    if goal.started_units >= goal.max_units:
        return False
    # units still in flight might pass; only start enough to cover the gap
    return goal.passed + goal.open_units < goal.quantity


def estimate_finish(goal: Goal, skills: RobotSkillModel, carriers: List[str], now: float,
                    qc_pass_rate: float) -> Optional[float]:
    """Rough completion estimate from learned durations, used to warn the
    human early when a deadline is at risk."""
    if not carriers:
        return None
    remaining = max(goal.quantity - goal.passed, 0)
    if remaining == 0:
        return now
    units = remaining / max(qc_pass_rate, 0.05)
    per_unit = sum(
        min(skills.expected_duration(r, a) for r in carriers)
        for a in ("navigate", "pick", "navigate", "navigate", "place")
    ) + DEFAULT_DURATION_S["quality_check"]
    parallel = max(1, len(carriers))
    return now + (units / parallel) * per_unit
