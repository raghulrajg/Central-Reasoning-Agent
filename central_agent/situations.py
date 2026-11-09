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
from typing import List, Optional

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

    def decide(self, incident: Incident, fleet: Fleet, job: Job, step: Step, now: float,
               explore: bool = True):
        """Returns (action, state, reason)."""
        allowed = self.allowed(fleet, job, step)
        state = self.encode(incident, fleet, job, step)

        prev = self.pending.get(step.step_id)
        if prev:
            # the last recovery for this step did not work
            self.learner.update(prev.state, prev.action, STEP_PENALTY - prev.extra_cost, state, allowed)

        if step.attempts >= MAX_ATTEMPTS:
            action, reason = "ESCALATE", f"safety rail: {step.attempts} attempts"
        else:
            action, reason = self.learner.select(state, allowed, explore=explore)

        first = prev.first_incident_at if prev else now
        cost = QUARANTINE_COST if action == "QUARANTINE_REASSIGN" else 0.0
        self.pending[step.step_id] = PendingRecovery(state, action, first, cost)
        if action in ("ESCALATE", "ROUTE_TO_FAIL"):
            self.resolve(step.step_id, now, ESCALATE_REWARD if action == "ESCALATE" else ROUTE_REWARD)
        return action, state, reason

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
