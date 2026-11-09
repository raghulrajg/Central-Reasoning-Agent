"""
Reinforcement-learning components.

RobotSkillModel  -- a Thompson-sampling contextual bandit. For every
                    (robot, action) it keeps a Beta posterior over success
                    probability and running mean/variance of duration. Robot
                    selection samples from these posteriors, so the agent
                    automatically prefers robots that succeed and finish fast,
                    while still occasionally re-testing robots it is unsure
                    about. Old evidence decays, so a robot that starts to
                    degrade (or gets repaired) is noticed. The same duration
                    statistics give learned, per-robot timeouts.

QLearner         -- tabular Q-learning with epsilon-greedy exploration and
                    optimistic initial values. Used for decisions where the
                    right answer depends on the situation and on what happens
                    next: failure recovery (retry, reassign, wait, quarantine,
                    escalate...) and conveyor quality control.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_DURATION_S = {"navigate": 20.0, "pick": 8.0, "place": 8.0, "quality_check": 5.0}


class RobotSkillModel:
    PRIOR_SUCCESS = 3.0  # Beta(3, 1): new robots start at 75 % expected success
    PRIOR_FAILURE = 1.0
    DECAY = 0.98  # forgetting per update, keeps the model adaptive
    SUCCESS_VALUE = 100.0  # utility of a finished step ...
    TIME_COST = 0.5  # ... minus this much per expected second

    def __init__(self, rng: Optional[random.Random] = None):
        self.rng = rng or random.Random()
        self.stats: Dict[str, Dict[str, float]] = {}

    @staticmethod
    def _key(robot_id: str, action: str) -> str:
        return f"{robot_id}|{action}"

    def _get(self, robot_id: str, action: str) -> Dict[str, float]:
        return self.stats.setdefault(
            self._key(robot_id, action),
            {"s": 0.0, "f": 0.0, "n": 0.0, "mean": 0.0, "m2": 0.0},
        )

    # ---- learning ----
    def update(self, robot_id: str, action: str, success: bool, duration: Optional[float]):
        st = self._get(robot_id, action)
        st["s"] *= self.DECAY
        st["f"] *= self.DECAY
        if success:
            st["s"] += 1.0
        else:
            st["f"] += 1.0
        if success and duration is not None and duration >= 0:
            # Welford, capped so the mean keeps tracking recent behaviour
            st["n"] = min(st["n"] + 1.0, 50.0)
            delta = duration - st["mean"]
            st["mean"] += delta / st["n"]
            st["m2"] = max(0.0, st["m2"] + delta * (duration - st["mean"]))

    # ---- queries ----
    def success_mean(self, robot_id: str, action: str) -> float:
        st = self._get(robot_id, action)
        a = self.PRIOR_SUCCESS + st["s"]
        b = self.PRIOR_FAILURE + st["f"]
        return a / (a + b)

    def success_sample(self, robot_id: str, action: str) -> float:
        st = self._get(robot_id, action)
        return self.rng.betavariate(self.PRIOR_SUCCESS + st["s"], self.PRIOR_FAILURE + st["f"])

    def evidence(self, robot_id: str, action: str) -> float:
        st = self._get(robot_id, action)
        return st["s"] + st["f"]

    def expected_duration(self, robot_id: str, action: str) -> float:
        st = self._get(robot_id, action)
        if st["n"] >= 1:
            return st["mean"]
        return DEFAULT_DURATION_S.get(action, 15.0)

    def timeout(self, robot_id: str, action: str) -> float:
        """How long to wait before declaring a step hung. Learned from this
        robot's own history; generous until there is enough data."""
        st = self._get(robot_id, action)
        default = DEFAULT_DURATION_S.get(action, 15.0)
        if st["n"] < 5:
            return max(default * 4, 30.0)
        std = math.sqrt(st["m2"] / max(st["n"] - 1, 1))
        return max(st["mean"] + 4 * std, st["mean"] * 2, 5.0)

    def choose(
        self, candidates: Sequence[str], actions: Sequence[str], explore: bool = True
    ) -> Tuple[Optional[str], Dict[str, float]]:
        """Pick the robot with the best (sampled) utility for doing all
        `actions` in sequence. Returns (robot_id, {robot_id: score})."""
        scores: Dict[str, float] = {}
        for rid in candidates:
            p = 1.0
            dur = 0.0
            for a in actions:
                p *= self.success_sample(rid, a) if explore else self.success_mean(rid, a)
                dur += self.expected_duration(rid, a)
            scores[rid] = p * self.SUCCESS_VALUE - dur * self.TIME_COST
        if not scores:
            return None, scores
        best = max(scores, key=scores.get)
        return best, scores

    # ---- persistence ----
    def to_dict(self) -> Dict:
        return {"stats": self.stats}

    def load_dict(self, data: Optional[Dict]):
        if data:
            self.stats = data.get("stats", {})


class QLearner:
    def __init__(
        self,
        name: str,
        actions: Iterable[str],
        rng: Optional[random.Random] = None,
        gamma: float = 0.9,
        epsilon: float = 0.3,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.995,
        optimistic_init: float = 5.0,
        priors: Optional[Dict[str, float]] = None,
        risky: Iterable[str] = (),
    ):
        self.name = name
        self.actions: List[str] = list(actions)
        self.rng = rng or random.Random()
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.optimistic_init = optimistic_init
        self.q: Dict[str, Dict[str, float]] = {}
        self.n: Dict[str, Dict[str, int]] = {}
        # Starting value per action before any experience (domain knowledge:
        # e.g. escalating to a human starts out looking expensive).
        self.priors: Dict[str, float] = dict(priors or {})
        # Actions never tried at random on live hardware (production mode,
        # i.e. when exploration_cap is set). They are still chosen when
        # learned to be best, and are explored freely in the simulator.
        self.risky = set(risky)
        self.exploration_cap: Optional[float] = None  # set in production

    def value(self, state: str, action: str) -> float:
        return self.q.get(state, {}).get(action, self.priors.get(action, self.optimistic_init))

    def visits(self, state: str, action: str) -> int:
        return self.n.get(state, {}).get(action, 0)

    def best(self, state: str, allowed: Sequence[str]) -> str:
        top = max(self.value(state, a) for a in allowed)
        ties = [a for a in allowed if self.value(state, a) == top]
        return self.rng.choice(ties)

    def select(self, state: str, allowed: Sequence[str], explore: bool = True) -> Tuple[str, str]:
        """Returns (action, reason)."""
        eps = self.epsilon
        if self.exploration_cap is not None:
            eps = min(eps, self.exploration_cap)
        if explore and self.rng.random() < eps:
            pool = list(allowed)
            if self.exploration_cap is not None:
                pool = [a for a in pool if a not in self.risky] or pool
            a = self.rng.choice(pool)
            return a, f"exploring (epsilon={eps:.2f})"
        a = self.best(state, allowed)
        return a, (
            f"learned best: Q={self.value(state, a):.2f} after {self.visits(state, a)} tries; "
            + ", ".join(f"{x}={self.value(state, x):.1f}" for x in allowed)
        )

    def update(
        self,
        state: str,
        action: str,
        reward: float,
        next_state: Optional[str] = None,
        next_allowed: Optional[Sequence[str]] = None,
    ):
        target = reward
        if next_state is not None and next_allowed:
            target += self.gamma * max(self.value(next_state, a) for a in next_allowed)
        n = self.n.setdefault(state, {}).get(action, 0) + 1
        self.n[state][action] = n
        lr = max(0.1, 1.0 / n)
        old = self.value(state, action)
        self.q.setdefault(state, {})[action] = old + lr * (target - old)
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def to_dict(self) -> Dict:
        return {"q": self.q, "n": self.n, "epsilon": self.epsilon}

    def load_dict(self, data: Optional[Dict]):
        if data:
            self.q = data.get("q", {})
            self.n = data.get("n", {})
            self.epsilon = data.get("epsilon", self.epsilon)
