"""
Deployment settings, read from environment variables (or a .env file).

Nothing secret has a default here: set MQTT_USERNAME / MQTT_PASSWORD in the
environment or in a .env file that is never committed.
"""

import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# --- MQTT -------------------------------------------------------------------
MQTT_BROKER_HOST = _env("MQTT_BROKER_HOST", "localhost")
MQTT_BROKER_PORT = int(_env("MQTT_BROKER_PORT", "1883"))
MQTT_USERNAME = _env("MQTT_USERNAME", "")
MQTT_PASSWORD = _env("MQTT_PASSWORD", "")
MQTT_CLIENT_ID = _env("MQTT_CLIENT_ID", "central_reasoning_agent")

# Topics the human / HMI uses. Plain text needs ("make 20 ABCD, urgent").
HMI_PROMPT_TOPIC = _env("HMI_PROMPT_TOPIC", "hmi/user_prompt")
# What the agent tells the human: plans, progress, goal done, alerts.
REPORT_TOPIC = _env("REPORT_TOPIC", "cra/reports")
ALERT_TOPIC = _env("ALERT_TOPIC", "cra/alerts")
# Every decision with its reason, for audit and debugging.
DECISION_TOPIC = _env("DECISION_TOPIC", "cra/decisions")

# Robot contract, identical to Task-Scheduler-Agent so robot_agent.py works as-is.
ROBOT_TASK_TOPIC = "robots/{robot_id}/{subsystem}/task"
ROBOT_STATUS_WILDCARD = "robots/+/+/status"

# Conveyor (conveyor_agent Opta sketch publishes every camera result here).
CONVEYOR_RESULT_TOPIC = _env("CONVEYOR_RESULT_TOPIC", "autonomous/product/Transformation")
CONVEYOR_COMMAND_TOPIC = _env("CONVEYOR_COMMAND_TOPIC", "conveyor/command")

# --- Files ------------------------------------------------------------------
FLEET_PATH = _env("FLEET_PATH", "fleet.json")
KNOWLEDGE_PATH = _env("KNOWLEDGE_PATH", "knowledge.db")

# --- LLM: the main reasoner. Tried in order; RL + rules if all fail. -------
# "claude"  Anthropic API (needs ANTHROPIC_API_KEY and internet)
# "ollama"  local model on your own server (works offline)
LLM_BACKENDS = _env("LLM_BACKENDS", "claude,ollama")
CLAUDE_MODEL = _env("CLAUDE_MODEL", "claude-opus-5-5")
OLLAMA_HOST = _env("OLLAMA_HOST", "localhost")
OLLAMA_PORT = int(_env("OLLAMA_PORT", "11434"))
OLLAMA_MODEL = _env("OLLAMA_MODEL", "qwen3:14b")
LLM_TIMEOUT_S = float(_env("LLM_TIMEOUT_S", "30"))
# Max wait for an incident decision before the RL policy decides instead.
LLM_DECISION_TIMEOUT_S = float(_env("LLM_DECISION_TIMEOUT_S", "20"))

# --- Behaviour --------------------------------------------------------------
TICK_INTERVAL_S = float(_env("TICK_INTERVAL_S", "0.5"))
SAVE_INTERVAL_S = float(_env("SAVE_INTERVAL_S", "30"))
# Exploration in production. Keep it low: the fleet is real hardware.
EXPLORATION = float(_env("EXPLORATION", "0.05"))
