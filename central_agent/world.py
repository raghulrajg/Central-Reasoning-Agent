"""
World model: what the agent believes about the fleet and the plant right now.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set


@dataclass
class RobotState:
    robot_id: str
    name: str
    kind: str
    zones: List[str]
    subsystems: Dict[str, Dict]  # name -> {"capabilities": set, "manipulator": bool}
    status: str = "idle"  # idle | busy | quarantined | attention
    job_id: Optional[str] = None
    quarantine_until: float = 0.0
    consecutive_failures: int = 0

    def capabilities(self) -> Set[str]:
        caps: Set[str] = set()
        for sub in self.subsystems.values():
            caps |= sub["capabilities"]
        return caps

    def subsystem_for(self, capability: str) -> Optional[str]:
        for name, sub in self.subsystems.items():
            if capability in sub["capabilities"]:
                return name
        return None

    def serves_zone(self, zone: str) -> bool:
        return "*" in self.zones or zone in self.zones

    def can(self, capability: str, zone: str) -> bool:
        return capability in self.capabilities() and self.serves_zone(zone)


class Fleet:
    CARRIER_CAPS = ("navigate", "pick", "place")

    def __init__(self, robots: List[RobotState], locations: List[str], defaults: Dict[str, str]):
        self.robots: Dict[str, RobotState] = {r.robot_id: r for r in robots}
        self.locations = locations
        self.defaults = defaults

    @classmethod
    def from_file(cls, path: str) -> "Fleet":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, data: Dict) -> "Fleet":
        robots = []
        for r in data["robots"]:
            subs = {
                name: {
                    "capabilities": set(sub.get("capabilities", [])),
                    "manipulator": bool(sub.get("manipulator", False)),
                }
                for name, sub in r.get("subsystems", {}).items()
            }
            robots.append(
                RobotState(
                    robot_id=r["id"],
                    name=r.get("name", r["id"]),
                    kind=r.get("type", "robot"),
                    zones=r.get("zones", ["*"]),
                    subsystems=subs,
                )
            )
        locations = data.get("locations") or sorted(
            {z for r in robots for z in r.zones if z != "*"}
        )
        defaults = data.get("defaults", {})
        return cls(robots, locations, defaults)

    def get(self, robot_id: str) -> Optional[RobotState]:
        return self.robots.get(robot_id)

    # ---- queries ----
    def idle_for(self, capability: str, zone: str, exclude: Set[str] = frozenset()) -> List[str]:
        return [
            r.robot_id
            for r in self.robots.values()
            if r.status == "idle" and r.robot_id not in exclude and r.can(capability, zone)
        ]

    def idle_carriers(self, zones: List[str], exclude: Set[str] = frozenset()) -> List[str]:
        return [
            r.robot_id
            for r in self.robots.values()
            if r.status == "idle"
            and r.robot_id not in exclude
            and all(c in r.capabilities() for c in self.CARRIER_CAPS)
            and all(r.serves_zone(z) for z in zones)
        ]

    def any_capable(self, capability: str, zone: str, exclude: Set[str] = frozenset()) -> bool:
        """Is there any robot (busy or not) that could ever do this?"""
        return any(
            r.can(capability, zone) and r.status != "attention" and r.robot_id not in exclude
            for r in self.robots.values()
        )

    def in_service(self) -> int:
        return sum(1 for r in self.robots.values() if r.status in ("idle", "busy"))

    # ---- state changes ----
    def claim(self, robot_id: str, job_id: str):
        r = self.robots[robot_id]
        r.status = "busy"
        r.job_id = job_id

    def release(self, robot_id: str):
        r = self.robots.get(robot_id)
        if r and r.status == "busy":
            r.status = "idle"
            r.job_id = None

    def quarantine(self, robot_id: str, until: float):
        r = self.robots[robot_id]
        r.status = "quarantined"
        r.job_id = None
        r.quarantine_until = until

    def needs_attention(self, robot_id: str):
        r = self.robots[robot_id]
        r.status = "attention"

    def restore(self, robot_id: str):
        r = self.robots[robot_id]
        r.status = "idle"
        r.job_id = None
        r.consecutive_failures = 0

    def tick(self, now: float) -> List[str]:
        """Return quarantined robots whose cooldown just ended."""
        back = []
        for r in self.robots.values():
            if r.status == "quarantined" and now >= r.quarantine_until:
                r.status = "idle"
                r.consecutive_failures = 0
                back.append(r.robot_id)
        return back

    def snapshot(self) -> Dict[str, Dict]:
        return {
            rid: {"status": r.status, "job": r.job_id}
            for rid, r in self.robots.items()
        }
