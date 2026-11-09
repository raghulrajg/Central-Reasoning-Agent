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

    def on_result(self, payload: Dict[str, Any], explore: bool = True) -> Optional[Dict[str, Any]]:
        """Feed one camera result. Returns a decision dict once per window."""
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

        action, reason = self.learner.select(s, CONVEYOR_ACTIONS, explore=explore)
        self.pending = (s, action)
        self.prev_ng = ng
        return {
            "command": action.lower(),
            "ng_rate": round(ng, 3),
            "invalid_rate": round(invalid, 3),
            "state": s,
            "reason": reason,
        }
