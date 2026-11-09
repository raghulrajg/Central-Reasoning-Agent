"""
CentralAgent: the single place where decisions are made.

The human states a need. From then on the agent:
  1. understands it            (LLM reasoner + rule parser)
  2. plans it                  (planner: goal -> stream of jobs, priority/deadline order)
  3. assigns robots            (RobotSkillModel: learned reliability + speed)
  4. executes and monitors     (dispatch over MQTT, learned per-robot timeouts)
  5. handles situations        (LLM decides, advised by the Q-learned RecoveryPolicy)
  6. supervises the conveyor   (LLM decides, advised by the Q-learned ConveyorSupervisor)
  7. keeps the human informed  (reports, and alerts only when it needs them)
  8. learns from every outcome (KnowledgeBase, persisted across restarts)

The LLM is the main reasoner for needs and problems; the RL modules give it
evidence from past outcomes, keep learning from whatever was decided, and
take over instantly when no LLM answers in time. Robot selection and
timeouts stay with the learned skill model, because they must be instant.

The class is transport-agnostic: it is given a publish(topic, payload)
function and a clock() function, so the exact same code runs against the
real MQTT fleet (service.py) and the simulator (simulator.py).
"""

from __future__ import annotations

import logging
import random
import itertools
import threading
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from . import config
from .conveyor import ACTION_HELP as CONVEYOR_HELP
from .conveyor import CONVEYOR_ACTIONS, ConveyorSupervisor
from .goal_parser import GoalParser
from .knowledge import KnowledgeBase
from .learning import RobotSkillModel
from .models import PRIORITY_NAMES, Goal, Incident, Job, Step
from .planner import build_job, estimate_finish, goal_order, needs_more_units
from .situations import ACTION_HELP as RECOVERY_HELP
from .situations import QUARANTINE_S, RecoveryPolicy
from .world import Fleet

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
        reasoner=None,
        llm_async: bool = False,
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

        self.reasoner = reasoner
        self.parser = GoalParser(fleet.locations, fleet.defaults, reasoner=reasoner)
        # In production LLM calls run on worker threads so robots never wait;
        # in the simulator they run inline for determinism.
        self._pool = ThreadPoolExecutor(max_workers=4) if (reasoner and llm_async) else None
        self._deciding: Dict[Any, Dict[str, Any]] = {}
        self._tokens = itertools.count()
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
        (also published on the report topic). The LLM call happens without
        holding the agent lock, so robots keep being served meanwhile."""
        with self._lock:
            now = self.clock()
            context = self.context_text()
        kind, value = self.parser.parse(text, now, context)
        with self._lock:
            if kind == "goal":
                reply = self.submit_goal(value)
            elif kind == "command":
                reply = self._command(value)
            else:  # "answer" or "unclear"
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
            obs = self.conveyor.observe(payload, explore=self.explore)
            if not obs:
                return
            situation = (f"Conveyor camera, last {self.conveyor.WINDOW} parts: NG rate {obs['ng_rate']:.0%}, "
                         f"invalid reads {obs['invalid_rate']:.0%}, NG trend {obs['trend']}. "
                         f"Lifetime: {self.conveyor.total_ng}/{self.conveyor.total} NG.")
            self._ask(("conveyor",), situation, CONVEYOR_ACTIONS, CONVEYOR_HELP,
                      self.conveyor.advice(obs["state"]), obs["rl_action"], obs["rl_reason"],
                      lambda a, r, m, src: self._apply_conveyor(obs, a, r, m, src))

    def _apply_conveyor(self, obs, action: str, reason: str, msg: Optional[str], source: str):
        self.conveyor.commit(obs, action)
        decision = {"command": action.lower(), "ng_rate": round(obs["ng_rate"], 3),
                    "invalid_rate": round(obs["invalid_rate"], 3), "decided_by": source, "reason": reason}
        self.publish(config.CONVEYOR_COMMAND_TOPIC, decision)
        self._decide("conveyor", f"{decision['command']} (NG {obs['ng_rate']:.0%}, invalid "
                     f"{obs['invalid_rate']:.0%}) by {source}: {reason}", decided_by=source)
        if action == "PAUSE_AND_ALERT" or msg:
            self._alert(msg or f"I paused the conveyor: NG rate {obs['ng_rate']:.0%}, invalid reads "
                        f"{obs['invalid_rate']:.0%}. Please check the line and camera.")

    # ================================================== asking the LLM brain
    def _ask(self, key, situation: str, allowed, help_text: Dict[str, str], advice: str,
             rl_action: str, rl_reason: str, apply):
        """Let the LLM decide, advised by RL. Falls back to the RL choice if
        there is no LLM, it fails, answers invalidly, or takes too long."""
        if self.reasoner is None:
            apply(rl_action, rl_reason, None, "rl")
            return
        token = next(self._tokens)
        fallback = lambda why: apply(rl_action, f"{rl_reason} ({why})", None, "rl")  # noqa: E731
        self._deciding[key] = {"token": token, "fallback": fallback,
                               "deadline": self.clock() + config.LLM_DECISION_TIMEOUT_S * 2 + 5}

        def finish(result):
            entry = self._deciding.get(key)
            if not entry or entry["token"] != token:
                return  # already handled by the timeout fallback
            del self._deciding[key]
            if result:
                apply(result["action"], result.get("reason", ""), result.get("message_to_human"),
                      f"llm:{self.reasoner.last_backend}")
            else:
                fallback("LLM unavailable")
            now = self.clock()
            self._release_jobs(now)
            self._dispatch_ready(now)

        def call():
            try:
                return self.reasoner.decide(situation, list(allowed), help_text, advice)
            except Exception:
                logger.exception("LLM decision failed")
                return None

        if self._pool is None:
            finish(call())
        else:
            def worker():
                result = call()
                with self._lock:
                    finish(result)
            self._pool.submit(worker)

    def _expire_decisions(self, now: float):
        for key, entry in list(self._deciding.items()):
            if now > entry["deadline"]:
                del self._deciding[key]
                entry["fallback"]("LLM too slow")

    def context_text(self) -> str:
        """Live state for the LLM."""
        lines = [self.status_text()]
        rel = self.robot_knowledge()
        if rel:
            lines.append("Learned reliability: " + "; ".join(
                f"{r}: " + ", ".join(f"{c} {p:.0%}" for c, p in caps.items()) for r, caps in rel.items()))
        recent = list(self.decisions)[-6:]
        if recent:
            lines.append("Recent decisions: " + " | ".join(d["reason"][:120] for d in recent))
        return "\n".join(lines)

    def tick(self):
        """Call periodically. Detects timeouts, returns robots from
        quarantine, releases new work, watches deadlines."""
        with self._lock:
            now = self.clock()
            for rid in self.fleet.tick(now):
                self._decide("robot_unquarantined", f"{rid} cooldown over, back in service", robot=rid)
            self._check_timeouts(now)
            self._expire_decisions(now)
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

        prop = self.recovery.propose(inc, self.fleet, job, step, explore=self.explore)
        if prop["forced"]:
            self._apply_recovery(job, step, inc, prop, prop["rl_action"], prop["rl_reason"], None, "rule")
            return
        step.state = "deciding"
        goal = self.goals[job.goal_id]
        situation = (
            f"{inc.kind.replace('_', ' ')}: '{step.action}' at {step.zone} on robot {step.robot_id} "
            f"({inc.detail or 'no detail'}), attempt {step.attempts}. Job {job.job_id} for goal "
            f"{goal.goal_id} ({goal.passed}/{goal.quantity} {goal.product} done, priority {goal.priority}"
            + (f", {int(goal.deadline - now)}s to deadline" if goal.deadline else "") + "). "
            + ("The product is ON the carrier robot, so the carrier cannot be swapped. " if job.picked else
               "The product has not been picked yet. ")
            + f"\nFleet: {self.fleet.snapshot()}"
        )
        self._ask(("step", step.step_id), situation, prop["allowed"], RECOVERY_HELP,
                  self.recovery.advice(prop["state"], prop["allowed"], step),
                  prop["rl_action"], prop["rl_reason"],
                  lambda a, r, m, src: self._apply_recovery(job, step, inc, prop, a, r, m, src))

    def _apply_recovery(self, job: Job, step: Step, inc: Incident, prop: Dict[str, Any], action: str,
                        reason: str, msg: Optional[str], source: str):
        if job.state != "active":
            return
        now = self.clock()
        step.state = "failed"  # was "deciding"; the action below sets what comes next
        state = prop["state"]
        self.recovery.commit(step.step_id, state, action, now)
        note = "" if source == "rl" or action == prop["rl_action"] else f" (RL suggested {prop['rl_action']})"
        self._decide("recovery", f"{inc.kind} on {step.action}@{step.zone} by {step.robot_id} "
                     f"(attempt {step.attempts}) -> {action} by {source}{note}: {reason}",
                     job=job.job_id, robot=step.robot_id, state=state, action=action, decided_by=source)
        self.kb.record(now, "incident", {"state": state, "action": action, "robot": step.robot_id,
                                         "decided_by": source, "rl_action": prop["rl_action"]})
        if msg and action != "ESCALATE":
            self._alert(msg)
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
                        f"for job {job.job_id} ({inc.detail or inc.kind}). {msg + ' ' if msg else ''}"
                        f"I've stopped that unit and kept everything else running. "
                        f"Reply '{failed_robot} fixed' when it is OK again.")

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
