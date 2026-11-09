"""
LLM reasoning layer: the agent's main brain.

Reinforcement learning only knows what it has been trained on, so on its own
it is not trustworthy in situations it has never seen. The LLM reasons about
every need and every problem from the live facts, with the RL statistics
handed to it as advice ("robot_03 has failed 33 % of picks; in this situation
RETRY_SAME has worked best before"). The RL keeps learning from the outcome
of whatever the LLM decided, so its advice improves over time.

Every LLM answer is validated before use: actions must be in the allowed
list, locations must exist. If the LLM is slow, unreachable or invalid, the
agent falls back to the next backend, and finally to RL and rules, so the
plant never waits on a model.

Backends (tried in order):
  ClaudeBackend   Anthropic API, Claude Opus 5.5 (best reasoning; needs internet)
  OllamaBackend   local model on your own server (works offline)
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from . import config

logger = logging.getLogger("llm")

SYSTEM_PROMPT = """You are the central reasoning agent of an automated factory cell. \
Humans only tell you what they need; you plan the work, run the robots and the conveyor, \
and solve problems yourself. Ask a human only when no safe automatic option is left.

The cell: mobile manipulators (AMR base + 6-DOF arm) carry each product unit from its \
source, through a quality-check (QC) vision station, to a success or reject destination. \
The robot that picks a unit must carry it until it places it. A conveyor with a camera \
reports OK/NG for parts. A reinforcement-learning module gives you statistics from past \
outcomes; treat them as evidence, not orders, and weigh them against the current facts.

Priorities: 1) safety of people and equipment, 2) never lose or damage product, \
3) meet the human's goal and deadline, 4) use robots efficiently. Be decisive and brief."""


# --------------------------------------------------------------- schemas
def _obj(props: Dict[str, Any], required: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"type": "object", "properties": props,
            "required": required or list(props), "additionalProperties": False}


def need_schema(locations: Sequence[str]) -> Dict[str, Any]:
    loc = {"anyOf": [{"type": "string", "enum": list(locations)}, {"type": "null"}]}
    return _obj({
        "kind": {"type": "string", "enum": ["goal", "command", "question", "unclear"]},
        "product": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "quantity": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "source": loc, "quality_check": loc, "success_dest": loc, "fail_dest": loc,
        "priority": {"type": "integer", "enum": [1, 2, 3]},
        "deadline_minutes": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "command": {"anyOf": [{"type": "string", "enum": ["status", "pause", "resume", "cancel", "robot_ok"]},
                              {"type": "null"}]},
        "target": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "reply": {"type": "string"},
    })


def decision_schema(allowed: Sequence[str]) -> Dict[str, Any]:
    return _obj({
        "action": {"type": "string", "enum": list(allowed)},
        "reason": {"type": "string"},
        "message_to_human": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    })


# --------------------------------------------------------------- backends
class Backend:
    name = "base"

    def complete_json(self, prompt: str, schema: Dict[str, Any], effort: str, timeout: float) -> Optional[Dict]:
        raise NotImplementedError

    def complete_text(self, prompt: str, effort: str, timeout: float) -> Optional[str]:
        raise NotImplementedError


class ClaudeBackend(Backend):
    name = "claude"

    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic  # optional dependency

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=1)
        self.model = model

    def _call(self, prompt: str, effort: str, timeout: float, output_config: Dict[str, Any]):
        # Refusal fallback: if a safety classifier declines, the API re-runs
        # the request on a fallback model instead of stopping.
        resp = self.client.with_options(timeout=timeout).beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason in ("refusal", "max_tokens"):
            logger.warning("Claude stopped with %s", resp.stop_reason)
            return None
        return next((b.text for b in resp.content if b.type == "text"), None)

    def complete_json(self, prompt, schema, effort, timeout):
        text = self._call(prompt, effort, timeout,
                          {"effort": effort, "format": {"type": "json_schema", "schema": schema}})
        return json.loads(text) if text else None

    def complete_text(self, prompt, effort, timeout):
        return self._call(prompt, effort, timeout, {"effort": effort})


class OllamaBackend(Backend):
    name = "ollama"

    def __init__(self, host: str, port: int, model: str):
        self.url = f"http://{host}:{port}/api/chat"
        self.model = model

    def _post(self, body: Dict[str, Any], timeout: float) -> str:
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())["message"]["content"]

    def complete_json(self, prompt, schema, effort, timeout):
        text = self._post({
            "model": self.model, "stream": False, "format": schema,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt + "\n\nAnswer with JSON only."}],
        }, timeout)
        return json.loads(text)

    def complete_text(self, prompt, effort, timeout):
        return self._post({
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt}],
        }, timeout)


def backends_from_config() -> List[Backend]:
    out: List[Backend] = []
    for name in [b.strip() for b in config.LLM_BACKENDS.split(",") if b.strip()]:
        try:
            if name == "claude":
                out.append(ClaudeBackend(config.CLAUDE_MODEL))
            elif name == "ollama":
                out.append(OllamaBackend(config.OLLAMA_HOST, config.OLLAMA_PORT, config.OLLAMA_MODEL))
        except Exception as e:  # e.g. anthropic package missing
            logger.warning("LLM backend %s unavailable: %s", name, e)
    return out


# --------------------------------------------------------------- reasoner
class LLMReasoner:
    """Asks the backends in order; returns None if none gives a valid answer."""

    def __init__(self, backends: List[Backend], decision_timeout_s: float = None):
        self.backends = backends
        self.decision_timeout_s = decision_timeout_s or config.LLM_DECISION_TIMEOUT_S
        self.last_backend: Optional[str] = None

    def _json(self, prompt, schema, effort, timeout) -> Optional[Dict]:
        for b in self.backends:
            t0 = time.time()
            try:
                out = b.complete_json(prompt, schema, effort, timeout)
                if out is not None:
                    self.last_backend = b.name
                    logger.info("LLM %s answered in %.1fs", b.name, time.time() - t0)
                    return out
            except Exception as e:
                logger.warning("LLM %s failed after %.1fs: %s", b.name, time.time() - t0, e)
        return None

    # ---- understanding the human ----
    def understand(self, text: str, locations: Sequence[str], defaults: Dict[str, str],
                   context: str) -> Optional[Dict[str, Any]]:
        prompt = (
            f"Known locations: {json.dumps(list(locations))}. Default route: {json.dumps(defaults)}.\n"
            f"Current state:\n{context}\n\n"
            f"The human wrote: {json.dumps(text)}\n\n"
            "Classify it. kind=goal for a production need (quantity = good units wanted; use null "
            "for anything not stated so defaults apply; priority 3 if urgent, 2 if they want it soon). "
            "kind=command for status/pause/resume/cancel (target = goal id or 'all') or for reporting "
            "a robot repaired (command=robot_ok, target = robot id). kind=question for anything they "
            "want explained; put the full answer in reply using the state above. kind=unclear if you "
            "need more information; put the question in reply. For goals and commands, reply is a "
            "one-sentence confirmation."
        )
        return self._json(prompt, need_schema(locations), "low", config.LLM_TIMEOUT_S)

    # ---- handling a situation ----
    def decide(self, situation: str, allowed: Sequence[str], descriptions: Dict[str, str],
               rl_advice: str) -> Optional[Dict[str, Any]]:
        options = "\n".join(f"- {a}: {descriptions.get(a, '')}" for a in allowed)
        prompt = (
            f"Situation:\n{situation}\n\nWhat past experience (reinforcement learning) says:\n{rl_advice}\n\n"
            f"Choose exactly one action:\n{options}\n\n"
            "Give a one-sentence reason. Fill message_to_human only if a person must do something."
        )
        out = self._json(prompt, decision_schema(allowed), "low", self.decision_timeout_s)
        if out and out.get("action") in allowed:
            return out
        return None
