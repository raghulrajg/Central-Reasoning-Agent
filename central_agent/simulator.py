"""
Digital-twin simulator.

A discrete-event simulation of the fleet and the conveyor, speaking the same
topics and payloads as the real hardware. It lets the agent learn offline
(train.py) before it touches real robots, and it is what the tests run on.

Robot profiles make the simulated fleet imperfect on purpose:
  fail   per-action failure probability
  speed  duration multiplier (1.0 = nominal)
  hang   probability a task never answers (lost message, frozen controller)

A simulated human answers "I need help" alerts after a delay by replying
"<robot> fixed", the same way the real operator would.

The conveyor has hidden faults that start at random:
  camera_drift  many invalid reads   -> fixed by recalibrate_camera
  speed_issue   many real NG parts   -> fixed by slow_down
pause_and_alert fixes both, but stops the line for a while.
"""

from __future__ import annotations

import heapq
import itertools
import json
import random
import re
from typing import Any, Callable, Dict, List, Optional

from . import config
from .brain import CentralAgent
from .knowledge import KnowledgeBase
from .learning import DEFAULT_DURATION_S
from .world import Fleet

DEFAULT_PROFILES: Dict[str, Dict[str, Any]] = {
    "robot_01": {"fail": {}, "speed": 1.0, "hang": 0.0},
    "robot_02": {"fail": {}, "speed": 0.9, "hang": 0.0},
    "robot_03": {"fail": {"pick": 0.35, "place": 0.2}, "speed": 1.3, "hang": 0.02},
    "robot_04": {"fail": {"navigate": 0.08}, "speed": 1.1, "hang": 0.0},
    "qc_01": {"fail": {}, "speed": 1.0, "hang": 0.0},
    "qc_02": {"fail": {"quality_check": 0.1}, "speed": 1.0, "hang": 0.12},
}
BASE_FAIL = 0.02


class Simulator:
    def __init__(
        self,
        fleet_data: Dict[str, Any],
        profiles: Optional[Dict[str, Dict[str, Any]]] = None,
        seed: int = 0,
        qc_pass_rate: float = 0.85,
        human_delay_s: float = 120.0,
        conveyor: bool = False,
        conveyor_fault_rate: float = 0.01,
        base_fail: float = BASE_FAIL,
    ):
        self.base_fail = base_fail
        self.fleet_data = fleet_data
        self.profiles = profiles if profiles is not None else DEFAULT_PROFILES
        self.rng = random.Random(seed)
        self.qc_pass_rate = qc_pass_rate
        self.human_delay_s = human_delay_s
        self.t = 0.0
        self._seq = itertools.count()
        self._events: List = []
        self.alerts: List[str] = []
        self.reports: List[Dict[str, Any]] = []
        self.published: List[tuple] = []
        self.agent: Optional[CentralAgent] = None
        self._prompts_pending = 0
        # conveyor model
        self.conveyor_on = conveyor
        self.conveyor_fault_rate = conveyor_fault_rate
        self.conveyor_faults: set = set()
        self.conveyor_slow_left = 0
        self.conveyor_paused_until = 0.0
        self.conveyor_cycle = 0
        self.conveyor_ng = 0
        self.conveyor_total = 0

    # ------------------------------------------------------------- wiring
    def make_agent(self, kb: Optional[KnowledgeBase] = None, explore: bool = True,
                   exploration_cap: Optional[float] = None, reasoner=None) -> CentralAgent:
        self.agent = CentralAgent(
            Fleet.from_dict(self.fleet_data), publish=self._on_publish, clock=lambda: self.t,
            kb=kb, rng=random.Random(self.rng.random()), explore=explore,
            exploration_cap=exploration_cap, reasoner=reasoner,
        )
        return self.agent

    def at(self, t: float, fn: Callable[[], None]):
        heapq.heappush(self._events, (t, next(self._seq), fn))

    def say_at(self, t: float, text: str):
        """The simulated human states a need at time t."""
        self._prompts_pending += 1

        def deliver():
            self._prompts_pending -= 1
            self.agent.handle_prompt(text)
        self.at(t, deliver)

    def _on_publish(self, topic: str, payload: Dict[str, Any]):
        self.published.append((self.t, topic, payload))
        m = re.match(r"^robots/([^/]+)/([^/]+)/task$", topic)
        if m:
            self._robot_task(m.group(1), m.group(2), payload)
        elif topic == config.CONVEYOR_COMMAND_TOPIC:
            self._conveyor_command(payload["command"])
        elif topic == config.ALERT_TOPIC:
            self.alerts.append(payload["text"])
            fix = re.search(r"Reply '(\w+) fixed'", payload["text"])
            if fix:
                rid = fix.group(1)
                self.at(self.t + self.human_delay_s, lambda: self.agent.handle_prompt(f"{rid} fixed"))
        elif topic == config.REPORT_TOPIC:
            self.reports.append(payload)

    # -------------------------------------------------------------- robots
    def _robot_task(self, robot_id: str, subsystem: str, task: Dict[str, Any]):
        prof = self.profiles.get(robot_id, {})
        action = task["action"]
        if self.rng.random() < prof.get("hang", 0.0):
            return  # never answers; the agent must notice by itself
        base = DEFAULT_DURATION_S.get(action, 10.0) * prof.get("speed", 1.0)
        duration = max(0.5, self.rng.lognormvariate(0, 0.15) * base)
        fail_p = prof.get("fail", {}).get(action, 0.0) + self.base_fail
        ok = self.rng.random() >= fail_p
        status: Dict[str, Any] = {"subtask_id": task["subtask_id"], "state": "done" if ok else "failed"}
        if not ok:
            status["error"] = f"simulated {action} fault"
        if ok and action == "quality_check":
            status["result"] = {"pass": self.rng.random() < self.qc_pass_rate}
        self.at(self.t + duration, lambda: self.agent.on_robot_status(robot_id, subsystem, status))

    # ------------------------------------------------------------ conveyor
    def _conveyor_step(self):
        if self.t < self.conveyor_paused_until:
            self.at(self.conveyor_paused_until, self._conveyor_step)
            return
        if self.rng.random() < self.conveyor_fault_rate:
            self.conveyor_faults.add(self.rng.choice(["camera_drift", "speed_issue"]))
        ng_p = 0.03 + (0.35 if "speed_issue" in self.conveyor_faults and self.conveyor_slow_left == 0 else 0.0)
        invalid_p = 0.01 + (0.4 if "camera_drift" in self.conveyor_faults else 0.0)
        self.conveyor_cycle += 1
        valid = self.rng.random() >= invalid_p
        ok = valid and self.rng.random() >= ng_p
        self.conveyor_total += 1
        self.conveyor_ng += int(not ok)
        payload = {"x": 0.0, "y": 0.0, "theta": 0.0, "result": "OK" if ok else "NG",
                   "valid": valid, "cycle": self.conveyor_cycle}
        self.agent.on_conveyor_result(payload)
        if self.conveyor_slow_left:
            self.conveyor_slow_left -= 1
            if self.conveyor_slow_left == 0:
                self.conveyor_faults.discard("speed_issue")
        self.at(self.t + (4.5 if self.conveyor_slow_left else 3.0), self._conveyor_step)

    def _conveyor_command(self, cmd: str):
        if cmd == "recalibrate_camera":
            self.conveyor_faults.discard("camera_drift")
            self.conveyor_paused_until = self.t + 20
        elif cmd == "slow_down":
            self.conveyor_slow_left = 40
        elif cmd == "pause_and_alert":
            self.conveyor_faults.clear()
            self.conveyor_paused_until = self.t + 120

    # ----------------------------------------------------------------- run
    def run(self, until: float, tick_s: float = 1.0, stop_when_idle: bool = True):
        if self.conveyor_on:
            self.at(self.t, self._conveyor_step)
        next_tick = self.t
        while self.t < until:
            if self._events and self._events[0][0] <= next_tick:
                t, _, fn = heapq.heappop(self._events)
                self.t = max(self.t, t)
                fn()
            else:
                self.t = next_tick
                self.agent.tick()
                next_tick += tick_s
                if stop_when_idle and self._all_goals_finished():
                    break

    def _all_goals_finished(self) -> bool:
        goals = self.agent.goals.values()
        return bool(goals) and self._prompts_pending == 0 and all(g.finished_at is not None for g in goals)


def load_fleet(path: str = "fleet.json") -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)
