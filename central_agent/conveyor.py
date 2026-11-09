"""
Conveyor supervisor.

Watches every camera result the conveyor_agent Opta publishes on
autonomous/product/Transformation ({"result": "OK"|"NG", "valid": bool, ...})
and, every WINDOW results, decides what the line should do. The decision is
learned with Q-learning: the reward is the NG and invalid-read rate of the
NEXT window minus the cost of the action, so over time the agent learns, for
example, that a burst of invalid reads is fixed by recalibrating the camera
while a rise in real NG parts is fixed by slowing the belt, and that pausing
the line is worth its cost only when things are really bad.

Commands go out on conveyor/command as {"command": "...", ...}.
Note: the current Opta deploy sketches only publish; they still need a
subscriber for conveyor/command to act on these commands.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from .learning import QLearner

CONVEYOR_ACTIONS = ["CONTINUE", "SLOW_DOWN", "RECALIBRATE_CAMERA", "PAUSE_AND_ALERT"]
ACTION_HELP = {
    "CONTINUE": "keep the line running as it is",
    "SLOW_DOWN": "run the belt slower for the next ~40 parts (fewer placement/handling defects)",
    "RECALIBRATE_CAMERA": "pause ~20 s and recalibrate the camera (fixes drift and invalid reads)",
    "PAUSE_AND_ALERT": "stop the line and ask a person to inspect it",
}
ACTION_COST = {"CONTINUE": 0.0, "SLOW_DOWN": 1.0, "RECALIBRATE_CAMERA": 1.5, "PAUSE_AND_ALERT": 4.0}


def _bucket(rate: float, edges=(0.05, 0.15, 0.3)) -> str:
    for i, e in enumerate(edges):
        if rate < e:
            return str(i)
    return str(len(edges))


class ConveyorSupervisor:
    WINDOW = 20

    def __init__(self, rng: Optional[random.Random] = None):
        self.learner = QLearner(
            "conveyor", CONVEYOR_ACTIONS, rng=rng, gamma=0.5,
            priors={a: -ACTION_COST[a] for a in CONVEYOR_ACTIONS},
            risky={"PAUSE_AND_ALERT"},
        )
        self.window: List[Dict[str, Any]] = []
        self.prev_ng: Optional[float] = None
        self.pending: Optional[Tuple[str, str]] = None  # (state, action)
        self.total = 0
        self.total_ng = 0
        self.last_rates: Tuple[float, float] = (0.0, 0.0)

    def state(self, ng: float, inv: float) -> str:
        trend = "flat"
        if self.prev_ng is not None:
            if ng > self.prev_ng + 0.05:
                trend = "up"
            elif ng < self.prev_ng - 0.05:
                trend = "down"
        return f"ng{_bucket(ng)}|inv{_bucket(inv)}|{trend}"

    def observe(self, payload: Dict[str, Any], explore: bool = True) -> Optional[Dict[str, Any]]:
        """Feed one camera result. Once per window, learns from the last
        decision and returns an observation with the RL policy's proposal."""
        self.window.append(payload)
        self.total += 1
        if str(payload.get("result", "NG")).upper() != "OK":
            self.total_ng += 1
        if len(self.window) < self.WINDOW:
            return None

        n = len(self.window)
        invalid = sum(1 for p in self.window if not p.get("valid", True)) / n
        ng = sum(1 for p in self.window if str(p.get("result", "NG")).upper() != "OK" and p.get("valid", True)) / n
        self.window = []
        self.last_rates = (ng, invalid)
        s = self.state(ng, invalid)
        if self.pending:
            ps, pa = self.pending
            reward = -10.0 * ng - 10.0 * invalid - ACTION_COST[pa]
            self.learner.update(ps, pa, reward, s, CONVEYOR_ACTIONS)
            self.pending = None
        trend = s.split("|")[-1]
        self.prev_ng = ng
        action, reason = self.learner.select(s, CONVEYOR_ACTIONS, explore=explore)
        return {"state": s, "ng_rate": ng, "invalid_rate": invalid, "trend": trend,
                "rl_action": action, "rl_reason": reason}

    def advice(self, state: str) -> str:
        return "\n".join(
            f"- {a}: expected value {self.learner.value(state, a):.2f}"
            + (f" from {self.learner.visits(state, a)} past windows" if self.learner.visits(state, a)
               else " (no experience yet)")
            for a in sorted(CONVEYOR_ACTIONS, key=lambda x: -self.learner.value(state, x)))

    def commit(self, obs: Dict[str, Any], action: str):
        self.pending = (obs["state"], action)

    def on_result(self, payload: Dict[str, Any], explore: bool = True) -> Optional[Dict[str, Any]]:
        """RL-only shortcut: observe and commit the RL proposal."""
        obs = self.observe(payload, explore)
        if obs is None:
            return None
        self.commit(obs, obs["rl_action"])
        return {"command": obs["rl_action"].lower(), "ng_rate": round(obs["ng_rate"], 3),
                "invalid_rate": round(obs["invalid_rate"], 3), "state": obs["state"],
                "reason": obs["rl_reason"]}
