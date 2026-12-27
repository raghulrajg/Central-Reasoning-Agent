"""
CentralAgent: the single place where decisions are made.

The human states a need. From then on the agent:
  1. understands it            (goal_parser)
  2. plans it                  (planner: goal -> stream of jobs, priority/deadline order)
  3. assigns robots            (RobotSkillModel: learned reliability + speed)
  4. executes and monitors     (dispatch over MQTT, learned per-robot timeouts)
  5. handles situations        (RecoveryPolicy: Q-learned recovery from failures)
  6. supervises the conveyor   (ConveyorSupervisor: Q-learned line control)
  7. keeps the human informed  (reports, and alerts only when it needs them)
  8. learns from every outcome (KnowledgeBase, persisted across restarts)

The class is transport-agnostic: it is given a publish(topic, payload)
function and a clock() function, so the exact same code runs against the
real MQTT fleet (service.py) and the simulator (simulator.py).
"""

from __future__ import annotations

import logging
import random
import threading
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from . import config
from .conveyor import ConveyorSupervisor
from .goal_parser import GoalParser
from .knowledge import KnowledgeBase
from .learning import RobotSkillModel
from .models import PRIORITY_NAMES, Goal, Incident, Job, Step
from .planner import build_job, estimate_finish, goal_order, needs_more_units
from .situations import QUARANTINE_S, RecoveryPolicy
from .world import Fleet

# A robot agent (Task-Scheduler-Agent robot_agent.py) answers every task with "accepted" before it
# starts, may report "running"/"progress", and ends it with one of these. Only these end a step.
TERMINAL_STATES = ("done", "failed", "cancelled")

logger = logging.getLogger("central_agent")

CARRIER_ACTIONS = ["navigate", "pick", "navigate", "navigate", "place"]
WAIT_BACKOFF_S = 10.0
NO_ROBOT_ALERT_S = 60.0

Publish = Callable[[str, Dict[str, Any]], None]


class CentralAgent:
    def __init__(
        self,
        fleet: Fleet,
        publish: Publish,
        clock: Callable[[], float],
        kb: Optional[KnowledgeBase] = None,
        rng: Optional[random.Random] = None,
        explore: bool = True,
        exploration_cap: Optional[float] = None,
        use_llm: Optional[bool] = None,
    ):
        self.fleet = fleet
        self.publish = publish
        self.clock = clock
        self.kb = kb or KnowledgeBase(":memory:")
        self.rng = rng or random.Random()
        self.explore = explore

        self.skills = RobotSkillModel(self.rng)
        self.recovery = RecoveryPolicy(self.skills, self.rng)
        self.conveyor = ConveyorSupervisor(self.rng)
        for learner in (self.recovery.learner, self.conveyor.learner):
            learner.exploration_cap = exploration_cap
        self._load()

        self.parser = GoalParser(fleet.locations, fleet.defaults, use_llm=use_llm)
        self.goals: Dict[str, Goal] = {}
        self.jobs: Dict[str, Job] = {}
        self.inflight: Dict[str, Tuple[str, str]] = {}  # subtask_id -> (job_id, step_id)
        self.decisions: Deque[Dict[str, Any]] = deque(maxlen=500)
        self.qc_seen = 0
        self.qc_passed = 0
        self._deadline_warned: set = set()
        self._no_robot_alerted: Dict[str, float] = {}
        self.metrics = {"steps_ok": 0, "steps_failed": 0, "timeouts": 0, "incidents": 0,
                        "escalations": 0, "jobs_passed": 0, "jobs_rejected": 0, "jobs_aborted": 0}
        self._lock = threading.RLock()

    # ================================================================ human
    def handle_prompt(self, text: str) -> str:
        """Entry point for anything the human says. Returns the reply text
        (also published on the report topic)."""
        with self._lock:
            now = self.clock()
            kind, value = self.parser.parse(text, now)
            if kind == "goal":
                reply = self.submit_goal(value)
            elif kind == "command":
                reply = self._command(value)
            else:
                reply = value
            self._report("reply", {"text": reply, "prompt": text})
            return reply

    def submit_goal(self, goal: Goal) -> str:
        with self._lock:
            now = self.clock()
            if not goal.created_at:
                goal.created_at = now
            self.goals[goal.goal_id] = goal
            route = f"{goal.source} -> QC at {goal.qc_zone} -> {goal.success_dest} (rejects to {goal.fail_dest})"
            dl = f", due in {int(goal.deadline - now)}s" if goal.deadline else ""
            carriers = len(self.fleet.idle_carriers([goal.source, goal.qc_zone, goal.success_dest]))
            plan = (f"Goal {goal.goal_id}: {goal.quantity} good {goal.product}, "
                    f"{PRIORITY_NAMES[goal.priority]} priority{dl}. Route: {route}. "
                    f"{carriers} carrier robots free now. I'll handle it and report when done.")
            self._decide("goal_accepted", plan, goal=goal.goal_id)
            self._release_jobs(now)
            self._dispatch_ready(now)
            return plan

    def _command(self, cmd: Dict[str, Any]) -> str:
        c = cmd["cmd"]
        if c == "status":
            return self.status_text()
        if c in ("pause", "resume", "cancel"):
            target = [self.goals[cmd["goal_id"]]] if cmd.get("goal_id") in self.goals else (
                list(self.goals.values()) if cmd.get("goal_id") is None else [])
            if not target:
                return f"I don't know goal {cmd.get('goal_id')}."
            new = {"pause": "paused", "resume": "active", "cancel": "cancelled"}[c]
            for g in target:
                if g.status in ("active", "paused"):
                    g.status = new
                    self._check_goal_end(g, self.clock())
            return f"{c.capitalize()}d {', '.join(g.goal_id for g in target)}. Units already moving will finish safely."
        if c == "robot_ok":
            rid = cmd["robot_id"]
            if rid not in self.fleet.robots:
                return f"I don't know robot {rid}."
            self.fleet.restore(rid)
            self._decide("robot_restored", f"{rid} back in service on human confirmation", robot=rid)
            self._dispatch_ready(self.clock())
            return f"Thanks, {rid} is back in service."
        return "Sorry, I didn't understand that."

    # ============================================================== events
    def on_robot_status(self, robot_id: str, subsystem: str, payload: Dict[str, Any]):
        if payload.get("state") not in TERMINAL_STATES:
            return  # accepted / running / progress: the robot is still working on it
        with self._lock:
            now = self.clock()
            ref = self.inflight.pop(payload.get("subtask_id"), None)
            if ref is None:
                return  # stale (timed-out attempt) or not ours
            job, step = self.jobs[ref[0]], self.jobs[ref[0]].steps[ref[1]]
            duration = now - (step.dispatched_at or now)
            ok = payload.get("state") == "done"
            self.skills.update(step.robot_id, step.action, ok, duration)
            self.kb.record(now, "step", {"robot": step.robot_id, "action": step.action,
                                         "ok": ok, "duration": duration})
            if ok:
                self.metrics["steps_ok"] += 1
                self._step_done(job, step, payload, now)
            else:
                self.metrics["steps_failed"] += 1
                self._incident(Incident("step_failed", job.job_id, step.step_id, step.robot_id,
                                        str(payload.get("error", "")), now), job, step, now)
            self._release_jobs(now)
            self._dispatch_ready(now)

    def on_conveyor_result(self, payload: Dict[str, Any]):
        with self._lock:
            decision = self.conveyor.on_result(payload, explore=self.explore)
            if not decision:
                return
            self.publish(config.CONVEYOR_COMMAND_TOPIC, decision)
            self._decide("conveyor", f"{decision['command']} (NG {decision['ng_rate']:.0%}, "
                         f"invalid {decision['invalid_rate']:.0%}): {decision['reason']}")
            if decision["command"] == "pause_and_alert":
                self._alert(f"I paused the conveyor: NG rate {decision['ng_rate']:.0%}, invalid reads "
                            f"{decision['invalid_rate']:.0%}. Please check the line and camera.")

    def tick(self):
        """Call periodically. Detects timeouts, returns robots from
        quarantine, releases new work, watches deadlines."""
        with self._lock:
            now = self.clock()
            for rid in self.fleet.tick(now):
                self._decide("robot_unquarantined", f"{rid} cooldown over, back in service", robot=rid)
            self._check_timeouts(now)
            self._release_jobs(now)
            self._dispatch_ready(now)
            self._check_deadlines(now)

    # ============================================================ planning
    def _release_jobs(self, now: float):
        waiting_for_carrier = sum(1 for j in self.jobs.values() if j.state == "active" and j.carrier_robot is None)
        for goal in goal_order([g for g in self.goals.values() if g.status == "active"], now):
            zones = [goal.source, goal.qc_zone, goal.success_dest, goal.fail_dest]
            free = len(self.fleet.idle_carriers(zones))
            while needs_more_units(goal) and waiting_for_carrier < free:
                job = build_job(goal, now)
                self.jobs[job.job_id] = job
                goal.started_units += 1
                waiting_for_carrier += 1
            self._check_goal_end(goal, now)

    def _dispatch_ready(self, now: float):
        active = sorted((j for j in self.jobs.values() if j.state == "active"),
                        key=lambda j: (-j.priority, j.created_at))
        for job in active:
            for step in job.live_steps():
                if step.state != "waiting" or now < step.not_before:
                    continue
                if step.depends_on and job.steps[step.depends_on].state not in ("done", "skipped"):
                    continue
                self._assign(job, step, now)

    def _assign(self, job: Job, step: Step, now: float):
        goal = self.goals[job.goal_id]
        if step.group == "carrier":
            if job.carrier_robot is None:
                zones = [goal.source, goal.qc_zone, goal.success_dest, goal.fail_dest]
                cands = self.fleet.idle_carriers(zones, exclude=job.excluded_carriers) or \
                    self.fleet.idle_carriers(zones)
                if not cands:
                    return
                rid, scores = self.skills.choose(cands, CARRIER_ACTIONS, explore=self.explore)
                self.fleet.claim(rid, job.job_id)
                job.carrier_robot = rid
                self._decide("carrier_selected", self._why(rid, scores), job=job.job_id, robot=rid)
            robot_id = job.carrier_robot
        else:
            if step.pinned_robot:
                r = self.fleet.get(step.pinned_robot)
                if r is None or r.status != "idle":
                    return  # wait for that specific robot
                robot_id = step.pinned_robot
            else:
                cands = self.fleet.idle_for(step.requires, step.zone, exclude=step.excluded) or \
                    self.fleet.idle_for(step.requires, step.zone)
                if not cands:
                    if not self.fleet.any_capable(step.requires, step.zone):
                        self._no_capable_robot(job, step, now)
                    return
                robot_id, scores = self.skills.choose(cands, [step.action], explore=self.explore)
                self._decide("inspector_selected", self._why(robot_id, scores), job=job.job_id, robot=robot_id)
            self.fleet.claim(robot_id, job.job_id)

        robot = self.fleet.get(robot_id)
        step.robot_id = robot_id
        step.subsystem = robot.subsystem_for(step.requires)
        step.attempts += 1
        step.state = "dispatched"
        step.dispatched_at = now
        payload = step.to_payload()
        self.inflight[payload["subtask_id"]] = (job.job_id, step.step_id)
        self.publish(config.ROBOT_TASK_TOPIC.format(robot_id=robot_id, subsystem=step.subsystem), payload)

    def _no_capable_robot(self, job: Job, step: Step, now: float):
        last = self._no_robot_alerted.get(step.step_id)
        if last is None or now - last > NO_ROBOT_ALERT_S * 10:
            self._no_robot_alerted[step.step_id] = now
            self._alert(f"No robot in service can do '{step.action}' at {step.zone} for job {job.job_id}. "
                        f"Waiting; tell me when a robot is fixed (e.g. 'qc_01 fixed').")

    # =========================================================== execution
    def _step_done(self, job: Job, step: Step, payload: Dict[str, Any], now: float):
        step.state = "done"
        robot = self.fleet.get(step.robot_id)
        if robot:
            robot.consecutive_failures = 0
        self.recovery.resolve(step.step_id, now)
        if step.action == "pick":
            job.picked = True
        if step.action == "quality_check":
            passed = bool((payload.get("result") or {}).get("pass", True))
            job.branch = "success" if passed else "fail"
            self.qc_seen += 1
            self.qc_passed += int(passed)
            self.fleet.release(step.robot_id)
        elif step.releases_robot:
            self.fleet.release(step.robot_id)
        if job.is_complete():
            self._finish_job(job, "passed" if job.branch == "success" else "rejected", now)

    def _finish_job(self, job: Job, outcome: str, now: float):
        job.state = "done" if outcome != "aborted" else "escalated"
        job.outcome = outcome
        job.finished_at = now
        goal = self.goals[job.goal_id]
        setattr(goal, {"passed": "passed", "rejected": "rejected", "aborted": "aborted"}[outcome],
                getattr(goal, outcome) + 1)
        self.metrics[f"jobs_{outcome}"] += 1
        self.kb.record(now, "job", {"job": job.job_id, "outcome": outcome,
                                    "carrier": job.carrier_robot, "duration": now - job.created_at})
        self._check_goal_end(goal, now)

    def _check_goal_end(self, goal: Goal, now: float):
        if goal.status not in ("active", "paused", "cancelled") or goal.finished_at:
            return
        if goal.passed >= goal.quantity:
            goal.status, goal.finished_at = "done", now
            self._report("goal_done", {**goal.summary(), "text":
                         f"Done: {goal.passed} good {goal.product} delivered to {goal.success_dest} "
                         f"({goal.rejected} rejected, {goal.aborted} needed help) in {int(now - goal.created_at)}s."})
        elif goal.open_units == 0 and (goal.status == "cancelled" or goal.started_units >= goal.max_units):
            if goal.status != "cancelled":
                goal.status = "failed"
                self._alert(f"Goal {goal.goal_id} stopped: only {goal.passed}/{goal.quantity} {goal.product} passed QC "
                            f"after {goal.started_units} units ({goal.rejected} rejected). Yield is too low "
                            f"to continue safely; please check the process.")
            goal.finished_at = now

    def _check_timeouts(self, now: float):
        for sid, (job_id, step_id) in list(self.inflight.items()):
            job = self.jobs[job_id]
            step = job.steps[step_id]
            if now - step.dispatched_at > self.skills.timeout(step.robot_id, step.action):
                del self.inflight[sid]
                self.metrics["timeouts"] += 1
                self.skills.update(step.robot_id, step.action, False, None)
                self._incident(Incident("step_timeout", job_id, step_id, step.robot_id,
                                        f"no answer after {now - step.dispatched_at:.0f}s", now), job, step, now)

    # ========================================================== situations
    def _incident(self, inc: Incident, job: Job, step: Step, now: float):
        self.metrics["incidents"] += 1
        step.state = "failed"
        robot = self.fleet.get(step.robot_id)
        if robot:
            robot.consecutive_failures += 1
        if step.group == "inspector":
            self.fleet.release(step.robot_id)

        action, state, reason = self.recovery.decide(inc, self.fleet, job, step, now, explore=self.explore)
        self._decide("recovery", f"{inc.kind} on {step.action}@{step.zone} by {step.robot_id} "
                     f"(attempt {step.attempts}) -> {action}: {reason}",
                     job=job.job_id, robot=step.robot_id, state=state, action=action)
        self.kb.record(now, "incident", {"state": state, "action": action, "robot": step.robot_id})
        failed_robot = step.robot_id

        if action == "RETRY_SAME":
            step.state, step.not_before = "waiting", now
            if step.group == "inspector":
                step.pinned_robot = failed_robot
        elif action == "WAIT_RETRY":
            step.state, step.not_before = "waiting", now + WAIT_BACKOFF_S * step.attempts
            step.pinned_robot = None
        elif action in ("REASSIGN", "QUARANTINE_REASSIGN"):
            step.pinned_robot = None
            if action == "QUARANTINE_REASSIGN":
                self.fleet.quarantine(failed_robot, now + QUARANTINE_S)
                self._report("info", {"text": f"Took {failed_robot} out of service for "
                                              f"{int(QUARANTINE_S)}s after repeated trouble; work moved to another robot."})
            if step.group == "carrier":
                job.excluded_carriers.add(failed_robot)
                if action == "REASSIGN":
                    self.fleet.release(failed_robot)
                job.carrier_robot = None
                for s in job.live_steps():  # new carrier starts from the source
                    if s.group == "carrier" and s.state in ("done", "failed"):
                        s.state = "waiting"
                        s.not_before = now
            else:
                step.excluded.add(failed_robot)
                step.state, step.not_before = "waiting", now
        elif action == "ROUTE_TO_FAIL":
            step.state = "skipped"
            job.branch = "fail"
            self.qc_seen += 1
        elif action == "ESCALATE":
            self.metrics["escalations"] += 1
            self.fleet.needs_attention(failed_robot)
            if job.carrier_robot and job.carrier_robot != failed_robot and job.picked:
                self.fleet.needs_attention(job.carrier_robot)  # it is holding the product
            elif job.carrier_robot and job.carrier_robot != failed_robot:
                self.fleet.release(job.carrier_robot)
            self._finish_job(job, "aborted", now)
            self._alert(f"I need help: {step.action} at {step.zone} failed {step.attempts}x on {failed_robot} "
                        f"for job {job.job_id} ({inc.detail or inc.kind}). I've stopped that unit and kept "
                        f"everything else running. Reply '{failed_robot} fixed' when it is OK again.")

    def _check_deadlines(self, now: float):
        for goal in self.goals.values():
            if goal.status != "active" or goal.deadline is None or goal.goal_id in self._deadline_warned:
                continue
            carriers = [r.robot_id for r in self.fleet.robots.values()
                        if r.status in ("idle", "busy") and all(c in r.capabilities() for c in Fleet.CARRIER_CAPS)]
            pass_rate = (self.qc_passed + 1) / (self.qc_seen + 2)
            eta = estimate_finish(goal, self.skills, carriers, now, pass_rate)
            if eta is not None and eta > goal.deadline:
                self._deadline_warned.add(goal.goal_id)
                if goal.priority < 3:
                    goal.priority = 3
                    for j in self.jobs.values():
                        if j.goal_id == goal.goal_id:
                            j.priority = 3
                self._alert(f"Goal {goal.goal_id} is at risk: estimated finish {int(eta - goal.deadline)}s after "
                            f"the deadline. I've raised it to urgent so it gets robots first.")

    # ============================================================ reporting
    def status_text(self) -> str:
        lines = []
        for g in self.goals.values():
            s = g.summary()
            lines.append(f"{s['goal_id']} {s['product']}: {s['passed']}/{s['quantity']} done, "
                         f"{s['in_progress']} in progress, {s['rejected']} rejected, {s['status']}")
        fleet = self.fleet.snapshot()
        busy = sum(1 for v in fleet.values() if v["status"] == "busy")
        out = [r for r, v in fleet.items() if v["status"] in ("quarantined", "attention")]
        lines.append(f"Fleet: {busy} busy, {len(fleet) - busy - len(out)} idle"
                     + (f", out of service: {', '.join(out)}" if out else ""))
        return "\n".join(lines) if lines else "Nothing to do right now."

    def robot_knowledge(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for rid, r in self.fleet.robots.items():
            for cap in sorted(r.capabilities()):
                if cap == "transport":
                    continue
                out.setdefault(rid, {})[cap] = round(self.skills.success_mean(rid, cap), 3)
        return out

    def _why(self, chosen: str, scores: Dict[str, float]) -> str:
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:4]
        return f"chose {chosen}; utility " + ", ".join(f"{r}={v:.0f}" for r, v in ranked)

    def _decide(self, kind: str, reason: str, **extra):
        rec = {"t": round(self.clock(), 2), "kind": kind, "reason": reason, **extra}
        self.decisions.append(rec)
        logger.info("[%s] %s", kind, reason)
        self.publish(config.DECISION_TOPIC, rec)

    def _report(self, kind: str, data: Dict[str, Any]):
        self.publish(config.REPORT_TOPIC, {"t": round(self.clock(), 2), "kind": kind, **data})

    def _alert(self, text: str):
        logger.warning("ALERT: %s", text)
        self.publish(config.ALERT_TOPIC, {"t": round(self.clock(), 2), "text": text})

    # ========================================================== persistence
    def _load(self):
        self.skills.load_dict(self.kb.load("skills"))
        self.recovery.learner.load_dict(self.kb.load("recovery"))
        self.conveyor.learner.load_dict(self.kb.load("conveyor"))

    def save(self):
        with self._lock:
            self.kb.save("skills", self.skills.to_dict())
            self.kb.save("recovery", self.recovery.learner.to_dict())
            self.kb.save("conveyor", self.conveyor.learner.to_dict())
