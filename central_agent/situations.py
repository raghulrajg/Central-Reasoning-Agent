"""
Situation handling: what to do when something goes wrong.

Every failure or timeout becomes an Incident. The agent describes the
situation as a compact state (what happened, how many attempts so far, how
reliable the robot involved has been, whether an alternative robot exists,
whether the product is already on the robot) and a Q-learner picks a recovery
action. When the step later succeeds, fails again, or is escalated, the
learner is rewarded, so the recovery policy improves with every incident.

Recovery actions:
  RETRY_SAME           send the same step to the same robot again
  WAIT_RETRY           back off, then retry (transient problems: blocked aisle,
                       network blip, busy QC station)
  REASSIGN             give the step to a different robot (only before the
                       product is picked, or for inspection steps)
  QUARANTINE_REASSIGN  take the robot out of service for a cooldown and
                       reassign; the robot rejoins automatically later
  ROUTE_TO_FAIL        inspection impossible: send the unit to the reject
                       destination instead of blocking the carrier
  ESCALATE             stop and ask the human (the only action that needs one)

Hard safety rails sit outside learning: a step is always escalated after
MAX_ATTEMPTS, and a carrier that already holds the product is never swapped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .learning import QLearner, RobotSkillModel
from .models import Incident, Job, Step
from .world import Fleet

RECOVERY_ACTIONS = [
    "RETRY_SAME",
    "WAIT_RETRY",
    "REASSIGN",
    "QUARANTINE_REASSIGN",
    "ROUTE_TO_FAIL",
    "ESCALATE",
]

# Sensible behaviour before any learning: retry or move the work, and only
# bother the human once that has clearly not worked (see MAX_ATTEMPTS).
RECOVERY_PRIORS = {
    "RETRY_SAME": 4.0,
    "REASSIGN": 4.0,
    "WAIT_RETRY": 3.0,
    "QUARANTINE_REASSIGN": 2.0,
    "ROUTE_TO_FAIL": 0.0,
    "ESCALATE": -6.0,
}

ACTION_HELP = {
    "RETRY_SAME": "send the same step to the same robot again",
    "WAIT_RETRY": "wait a little (10 s x attempts), then retry; good for transient problems",
    "REASSIGN": "give the step to a different robot (new carrier starts again from the source)",
    "QUARANTINE_REASSIGN": "take this robot out of service for 5 minutes and give the step to another robot",
    "ROUTE_TO_FAIL": "skip inspection and send the unit to the reject destination",
    "ESCALATE": "stop this unit, mark the robot as needing a person, and alert the human",
}

MAX_ATTEMPTS = 6
QUARANTINE_S = 300.0
STEP_PENALTY = -2.0  # recovery tried, step failed again
SUCCESS_REWARD = 10.0
ROUTE_REWARD = 1.0  # unit is safe but lost
ESCALATE_REWARD = -6.0  # human time is expensive
TIME_COST_PER_S = 0.05
# Taking a robot out of service costs the fleet capacity it would have
# delivered during the cooldown; without this the learner over-quarantines.
QUARANTINE_COST = TIME_COST_PER_S * QUARANTINE_S * 0.5


@dataclass
class PendingRecovery:
    state: str
    action: str
    first_incident_at: float
    extra_cost: float = 0.0


def reliability_bucket(p: float) -> str:
    if p < 0.6:
        return "low"
    if p < 0.85:
        return "mid"
    return "high"


class RecoveryPolicy:
    def __init__(self, skills: RobotSkillModel, rng=None):
        self.skills = skills
        self.learner = QLearner(
            "recovery", RECOVERY_ACTIONS, rng=rng, gamma=0.9,
            priors=RECOVERY_PRIORS, risky={"ESCALATE", "QUARANTINE_REASSIGN"},
        )
        self.pending: dict = {}  # step_id -> PendingRecovery

    def alternatives_exist(self, fleet: Fleet, job: Job, step: Step) -> bool:
        exclude = {step.robot_id} if step.robot_id else set()
        if step.group == "carrier":
            return any(
                r.robot_id not in exclude
                and r.status in ("idle", "busy")
                and all(c in r.capabilities() for c in Fleet.CARRIER_CAPS)
                for r in fleet.robots.values()
            )
        return any(
            r.robot_id not in exclude and r.status in ("idle", "busy") and r.can(step.requires, step.zone)
            for r in fleet.robots.values()
        )

    def allowed(self, fleet: Fleet, job: Job, step: Step) -> List[str]:
        acts = ["WAIT_RETRY", "ESCALATE"]
        robot = fleet.get(step.robot_id) if step.robot_id else None
        if robot and robot.status in ("idle", "busy"):
            acts.insert(0, "RETRY_SAME")
        swappable = step.group == "inspector" or not job.picked
        if swappable and step.robot_id and self.alternatives_exist(fleet, job, step):
            acts += ["REASSIGN", "QUARANTINE_REASSIGN"]
        if step.action == "quality_check":
            acts.append("ROUTE_TO_FAIL")
        return acts

    def encode(self, incident: Incident, fleet: Fleet, job: Job, step: Step) -> str:
        rel = self.skills.success_mean(step.robot_id, step.action) if step.robot_id else 0.75
        alt = step.robot_id is not None and self.alternatives_exist(fleet, job, step)
        return "|".join([
            incident.kind,
            step.action,
            f"att{min(step.attempts, 3)}",
            f"rel-{reliability_bucket(rel)}",
            "alt" if alt else "noalt",
            "carrying" if job.picked else "empty",
        ])

    def propose(self, incident: Incident, fleet: Fleet, job: Job, step: Step,
                explore: bool = True) -> Dict:
        """Describe the situation and the RL policy's own choice. Also
        penalises the previous recovery for this step, since it failed."""
        allowed = self.allowed(fleet, job, step)
        state = self.encode(incident, fleet, job, step)
        prev = self.pending.get(step.step_id)
        if prev:
            self.learner.update(prev.state, prev.action, STEP_PENALTY - prev.extra_cost, state, allowed)
        forced = step.attempts >= MAX_ATTEMPTS
        if forced:
            action, reason = "ESCALATE", f"safety rail: {step.attempts} attempts"
        else:
            action, reason = self.learner.select(state, allowed, explore=explore)
        return {"state": state, "allowed": allowed, "rl_action": action, "rl_reason": reason,
                "forced": forced}

    def advice(self, state: str, allowed: List[str], step: Step) -> str:
        """What experience says, in words, for the LLM."""
        lines = []
        for a in sorted(allowed, key=lambda x: -self.learner.value(state, x)):
            n = self.learner.visits(state, a)
            lines.append(f"- {a}: expected value {self.learner.value(state, a):.1f} "
                         + (f"from {n} past cases" if n else "(no experience yet; prior only)"))
        if step.robot_id:
            p = self.skills.success_mean(step.robot_id, step.action)
            ev = self.skills.evidence(step.robot_id, step.action)
            lines.append(f"- {step.robot_id} succeeds at {step.action} {p:.0%} of the time "
                         f"(evidence weight {ev:.0f}); typical duration "
                         f"{self.skills.expected_duration(step.robot_id, step.action):.0f}s")
        return "\n".join(lines)

    def commit(self, step_id: str, state: str, action: str, now: float):
        """Record the action finally taken (by the LLM or the RL) so the
        outcome can be learned from either way."""
        prev = self.pending.get(step_id)
        first = prev.first_incident_at if prev else now
        cost = QUARANTINE_COST if action == "QUARANTINE_REASSIGN" else 0.0
        self.pending[step_id] = PendingRecovery(state, action, first, cost)
        if action in ("ESCALATE", "ROUTE_TO_FAIL"):
            self.resolve(step_id, now, ESCALATE_REWARD if action == "ESCALATE" else ROUTE_REWARD)

    def resolve(self, step_id: str, now: float, reward: Optional[float] = None):
        """The incident chain for this step is over. Without an explicit
        reward this means the step succeeded."""
        prev = self.pending.pop(step_id, None)
        if not prev:
            return
        if reward is None:
            reward = SUCCESS_REWARD
        reward -= TIME_COST_PER_S * (now - prev.first_incident_at) + prev.extra_cost
        self.learner.update(prev.state, prev.action, reward)
