"""
Understanding the human's need.

The human only says what they want ("make 20 ABCD, rejects to waste, it's
urgent, done within 30 minutes"). This module turns that into a Goal, or into
a control command ("status", "pause", "robot_03 is fixed").

An LLM (local Ollama by default) is used when reachable, and a deterministic
rule-based parser always runs as well: it fills in anything the LLM missed and
is the full fallback when no LLM is available. Every location is validated
against the fleet's known locations, so a hallucinated place can never reach
a robot.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

from . import config
from .models import Goal

logger = logging.getLogger("goal_parser")

_STOP_WORDS = {
    "I", "A", "AN", "THE", "QC", "OK", "NG", "AMR", "ASAP", "PLEASE", "AND", "TO",
    "FROM", "OF", "UNITS", "UNIT", "PCS", "PIECES",
}


def _norm(loc: str) -> str:
    return loc.lower().replace("_", " ")


class GoalParser:
    def __init__(self, locations: List[str], defaults: Dict[str, str], use_llm: Optional[bool] = None):
        self.locations = locations
        self.defaults = {
            "source": "manufacturing_1",
            "quality_check": "quality_station",
            "success_dest": "package_area",
            "fail_dest": "waste_area",
            **defaults,
        }
        self.use_llm = (config.LLM_BACKEND == "ollama") if use_llm is None else use_llm

    # ------------------------------------------------------------------ API
    def parse(self, text: str, now: float) -> Tuple[str, Any]:
        """Returns ("goal", Goal) | ("command", dict) | ("unclear", question)."""
        text = text.strip()
        cmd = self._command(text)
        if cmd:
            return "command", cmd

        fields = self._rules(text, now)
        if self.use_llm:
            llm = self._llm(text)
            if llm:
                for k, v in llm.items():
                    if v is not None and k not in fields.get("_explicit", set()):
                        fields[k] = v

        if not fields.get("product"):
            return "unclear", "Which product should I work on? For example: 'make 10 ABCD'."

        goal = Goal(
            goal_id="g-" + uuid.uuid4().hex[:6],
            product=str(fields["product"]),
            quantity=max(1, int(fields.get("quantity") or 1)),
            source=fields.get("source") or self.defaults["source"],
            qc_zone=fields.get("quality_check") or self.defaults["quality_check"],
            success_dest=fields.get("success_dest") or self.defaults["success_dest"],
            fail_dest=fields.get("fail_dest") or self.defaults["fail_dest"],
            priority=int(fields.get("priority") or 1),
            deadline=fields.get("deadline"),
            raw_text=text,
            created_at=now,
        )
        return "goal", goal

    # ------------------------------------------------------------- commands
    def _command(self, text: str) -> Optional[Dict[str, Any]]:
        t = text.lower().strip(" .!?")
        if t in ("status", "report", "how are things", "what's happening", "whats happening"):
            return {"cmd": "status"}
        m = re.match(r"^(pause|stop|hold)(?:\s+(all|g-\w+))?$", t)
        if m:
            return {"cmd": "pause", "goal_id": m.group(2) if m.group(2) not in (None, "all") else None}
        m = re.match(r"^(resume|continue|go)(?:\s+(all|g-\w+))?$", t)
        if m:
            return {"cmd": "resume", "goal_id": m.group(2) if m.group(2) not in (None, "all") else None}
        m = re.match(r"^cancel\s+(all|g-\w+)$", t)
        if m:
            return {"cmd": "cancel", "goal_id": None if m.group(1) == "all" else m.group(1)}
        m = re.match(r"^(\w+)\s+(?:is\s+)?(fixed|repaired|ok|ready|back)$", t)
        if m:
            return {"cmd": "robot_ok", "robot_id": m.group(1)}
        return None

    # ---------------------------------------------------------------- rules
    def _rules(self, text: str, now: float) -> Dict[str, Any]:
        out: Dict[str, Any] = {"_explicit": set()}
        low = text.lower()

        # where: look at the words just before each mentioned location
        found = []
        for loc in self.locations:
            for pat in {loc.lower(), _norm(loc)}:
                for m in re.finditer(re.escape(pat), low):
                    found.append((m.start(), loc))
        found.sort()
        seen = set()
        for pos, loc in found:
            if (pos, loc) in seen:
                continue
            seen.add((pos, loc))
            before = low[max(0, pos - 40):pos]
            if re.search(r"\b(reject|fail|bad|ng|nok|defect|scrap)\w*[^.,;]*?(to|into|in)\s+(the\s+)?$", before):
                key = "fail_dest"
            elif re.search(r"(from|take|pick\w*|collect)\s+(the\s+)?(\w+\s+)?$", before):
                key = "source"
            elif re.search(r"(check|inspect|qc|quality)\w*\s+(at|in|on)\s+(the\s+)?$", before):
                key = "quality_check"
            elif re.search(r"(to|into|in|deliver\w*|send|ship)\s+(the\s+)?$", before):
                key = "success_dest"
            else:
                continue
            if key not in out:
                out[key] = loc
                out["_explicit"].add(key)

        # how many
        m = re.search(r"\b(\d{1,5})\b(?!\s*(min|minute|minutes|m|h|hr|hrs|hour|hours|s|sec|seconds)\b)", low)
        if m:
            out["quantity"] = int(m.group(1))
            out["_explicit"].add("quantity")

        # what
        product = None
        m = re.search(r"\bproduct\s+([A-Za-z0-9][\w-]*)", text, re.I)
        if m:
            product = m.group(1)
        if not product:
            locs = {l.upper() for l in self.locations}
            for tok in re.findall(r"\b[A-Z][A-Z0-9_-]{1,}\b", text):
                if tok not in _STOP_WORDS and tok not in locs:
                    product = tok
                    break
        if not product:
            m = re.search(
                r"\b(?:make|produce|build|process|move|take|run|need)\s+(?:\d+\s+)?(?:units?\s+of\s+|pcs\s+of\s+)?(?:the\s+)?([A-Za-z][\w-]*)",
                text,
                re.I,
            )
            if m and m.group(1).lower() not in ("units", "unit", "products", "product", "some", "more"):
                product = m.group(1)
        if product:
            out["product"] = product
            out["_explicit"].add("product")

        # how urgent
        if re.search(r"\b(urgent|asap|immediately|right now|emergency|critical)\b", low):
            out["priority"] = 3
        elif re.search(r"\b(high priority|priority|rush|quick|quickly|soon|fast)\b", low):
            out["priority"] = 2
        if "priority" in out:
            out["_explicit"].add("priority")

        # by when
        m = re.search(r"\b(?:within|in|by|under)\s+(\d+)\s*(s|sec|seconds|m|min|mins|minutes|h|hr|hrs|hours)\b", low)
        if m:
            n = int(m.group(1))
            unit = m.group(2)
            mult = 1 if unit.startswith("s") else 3600 if unit.startswith("h") else 60
            out["deadline"] = now + n * mult
            out["_explicit"].add("deadline")
        return out

    # ------------------------------------------------------------------ LLM
    def _llm(self, text: str) -> Optional[Dict[str, Any]]:
        system = (
            "You convert a factory manager's request into JSON. Locations MUST be one of "
            f"{json.dumps(self.locations)} or null. Keys: product (string), quantity (integer, "
            "good units wanted, default 1), source, quality_check, success_dest, fail_dest "
            "(locations or null), priority (1 normal, 2 high, 3 urgent). Output JSON only."
        )
        url = f"http://{config.OLLAMA_HOST}:{config.OLLAMA_PORT}/api/generate"
        body = json.dumps(
            {"model": config.OLLAMA_MODEL, "prompt": text, "system": system, "stream": False, "format": "json"}
        ).encode()
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT_S) as resp:
                raw = json.loads(resp.read().decode()).get("response", "{}")
            data = json.loads(raw)
        except Exception as e:  # unreachable, slow, or bad JSON: rules take over
            logger.info("LLM unavailable, using rule parser only (%s)", e)
            return None
        clean: Dict[str, Any] = {}
        if isinstance(data.get("product"), str) and data["product"].strip():
            clean["product"] = data["product"].strip()
        for k in ("source", "quality_check", "success_dest", "fail_dest"):
            if data.get(k) in self.locations:
                clean[k] = data[k]
        try:
            q = int(data.get("quantity"))
            if 1 <= q <= 100000:
                clean["quantity"] = q
        except (TypeError, ValueError):
            pass
        if data.get("priority") in (1, 2, 3):
            clean["priority"] = data["priority"]
        return clean
