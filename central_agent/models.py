"""Core data types shared by every part of the agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

PRIORITY_NAMES = {1: "normal", 2: "high", 3: "urgent"}


@dataclass
class Goal:
    """A need stated by the human. The agent owns everything below this."""

    goal_id: str
    product: str
    quantity: int = 1  # good (QC-passed) units wanted
    source: str = "manufacturing_1"
    qc_zone: str = "quality_station"
    success_dest: str = "package_area"
    fail_dest: str = "waste_area"
    priority: int = 1  # 1 normal, 2 high, 3 urgent
    deadline: Optional[float] = None  # absolute time (agent clock), or None
    raw_text: str = ""
    created_at: float = 0.0
    # progress, maintained by the agent
    status: str = "active"  # active | paused | done | failed | cancelled
    started_units: int = 0
    passed: int = 0
    rejected: int = 0
    aborted: int = 0
    max_units: int = 0  # cap on units started, so bad yield can't loop forever
    finished_at: Optional[float] = None

    def __post_init__(self):
        if self.max_units <= 0:
            self.max_units = max(self.quantity * 3, self.quantity + 2)

    @property
    def open_units(self) -> int:
        return self.started_units - self.passed - self.rejected - self.aborted

    def summary(self) -> Dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "product": self.product,
            "quantity": self.quantity,
            "priority": PRIORITY_NAMES.get(self.priority, str(self.priority)),
            "status": self.status,
            "passed": self.passed,
            "rejected": self.rejected,
            "aborted": self.aborted,
            "in_progress": self.open_units,
        }


@dataclass
class Step:
    """One atomic action on one robot subsystem. The fields in to_payload()
    are exactly what Task-Scheduler-Agent's robot_agent.py expects."""

    step_id: str
    job_id: str
    action: str  # navigate | pick | place | quality_check
    target: str
    zone: str
    requires: str  # capability
    group: str  # "carrier" (same robot whole job) | "inspector"
    depends_on: Optional[str] = None
    branch: Optional[str] = None  # "success" | "fail" | None
    releases_robot: bool = False
    require_manipulator: Optional[bool] = None

    # runtime
    state: str = "waiting"  # waiting | dispatched | done | failed | skipped
    robot_id: Optional[str] = None
    subsystem: Optional[str] = None
    dispatched_at: Optional[float] = None
    not_before: float = 0.0  # set by WAIT_RETRY recovery
    attempts: int = 0
    pinned_robot: Optional[str] = None  # set by RETRY_SAME recovery
    excluded: Set[str] = field(default_factory=set)  # set by REASSIGN recovery

    def to_payload(self) -> Dict[str, Any]:
        return {
            "subtask_id": f"{self.step_id}.a{self.attempts}",
            "task_id": self.job_id,
            "action": self.action,
            "target": self.target,
            "zone": self.zone,
            "requires": [self.requires],
            "require_manipulator": self.require_manipulator,
            "branch": self.branch,
            "group": self.group,
        }


@dataclass
class Job:
    """One unit of product carried from source through QC to a destination."""

    job_id: str
    goal_id: str
    priority: int
    steps: Dict[str, Step] = field(default_factory=dict)
    order: List[str] = field(default_factory=list)
    carrier_robot: Optional[str] = None
    picked: bool = False  # once True the product is physically on the carrier
    excluded_carriers: Set[str] = field(default_factory=set)
    branch: Optional[str] = None
    state: str = "active"  # active | done | aborted | escalated
    outcome: Optional[str] = None  # "passed" | "rejected" | "aborted"
    created_at: float = 0.0
    finished_at: Optional[float] = None

    def add(self, step: Step):
        self.steps[step.step_id] = step
        self.order.append(step.step_id)

    def live_steps(self) -> List[Step]:
        """Steps on the path that is actually going to run."""
        return [
            self.steps[s]
            for s in self.order
            if self.steps[s].branch is None or self.steps[s].branch == self.branch
        ]

    def is_complete(self) -> bool:
        if self.branch is None:
            return False
        return all(s.state in ("done", "skipped") for s in self.live_steps())


@dataclass
class Incident:
    """Something went wrong; the situation handler decides what to do."""

    kind: str  # step_failed | step_timeout | robot_offline | no_capable_robot
    job_id: str
    step_id: str
    robot_id: Optional[str]
    detail: str = ""
    at: float = 0.0
