"""
Production entry point: runs the CentralAgent against the real plant over MQTT.

    python3 -m central_agent.service

Subscribes:
    hmi/user_prompt                      human needs and commands (plain text)
    robots/+/+/status                    robot acks (Task-Scheduler-Agent contract)
    autonomous/product/Transformation    conveyor camera results (conveyor_agent)
Publishes:
    robots/<id>/<subsystem>/task         work for robots
    conveyor/command                     line decisions
    cra/reports, cra/alerts, cra/decisions
"""

from __future__ import annotations

import json
import logging
import signal
import threading
import time

from . import config
from .brain import CentralAgent
from .knowledge import KnowledgeBase
from .llm import LLMReasoner, backends_from_config, warm_up
from .world import Fleet

logger = logging.getLogger("central_agent.service")


def _make_client():
    import paho.mqtt.client as mqtt

    try:  # paho-mqtt >= 2.0
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, client_id=config.MQTT_CLIENT_ID, clean_session=True)
    except AttributeError:  # paho-mqtt 1.x
        client = mqtt.Client(client_id=config.MQTT_CLIENT_ID, clean_session=True)
    if config.MQTT_USERNAME:
        client.username_pw_set(config.MQTT_USERNAME, config.MQTT_PASSWORD)
    return client


class Service:
    def __init__(self):
        self.client = _make_client()
        self.kb = KnowledgeBase(config.KNOWLEDGE_PATH)
        backends = backends_from_config()
        warm_up(backends)
        reasoner = LLMReasoner(backends) if backends else None
        logger.info("LLM reasoner: %s", ", ".join(b.name for b in backends) or "none (RL + rules only)")
        self.agent = CentralAgent(
            Fleet.from_file(config.FLEET_PATH),
            publish=self._publish,
            clock=time.time,
            kb=self.kb,
            exploration_cap=config.EXPLORATION,
            reasoner=reasoner,
            llm_async=True,
        )
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self._stop = threading.Event()

    def _publish(self, topic, payload):
        self.client.publish(topic, json.dumps(payload), qos=1)

    def _on_connect(self, client, userdata, flags, rc):
        logger.info("Connected to MQTT broker %s:%s (rc=%s)", config.MQTT_BROKER_HOST, config.MQTT_BROKER_PORT, rc)
        for topic in (config.HMI_PROMPT_TOPIC, config.ROBOT_STATUS_WILDCARD, config.CONVEYOR_RESULT_TOPIC):
            client.subscribe(topic, qos=1)
        logger.info("Central agent ready. Tell it what you need on '%s'.", config.HMI_PROMPT_TOPIC)

    def _on_message(self, client, userdata, msg):
        try:
            if msg.topic == config.HMI_PROMPT_TOPIC:
                text = msg.payload.decode("utf-8")
                try:  # accept {"text": "..."} as well as plain text
                    obj = json.loads(text)
                    if isinstance(obj, dict) and "text" in obj:
                        text = obj["text"]
                except ValueError:
                    pass
                # the LLM may take seconds: never block the MQTT network thread
                threading.Thread(target=self.agent.handle_prompt, args=(text,), daemon=True).start()
                return
            payload = json.loads(msg.payload.decode("utf-8"))
            if msg.topic == config.CONVEYOR_RESULT_TOPIC:
                self.agent.on_conveyor_result(payload)
                return
            parts = msg.topic.split("/")
            if len(parts) == 4 and parts[0] == "robots" and parts[3] == "status":
                self.agent.on_robot_status(parts[1], parts[2], payload)
        except Exception:
            logger.exception("Error handling message on %s", msg.topic)

    def run_forever(self):
        self.client.connect(config.MQTT_BROKER_HOST, config.MQTT_BROKER_PORT, keepalive=60)
        self.client.loop_start()
        last_save = time.time()
        try:
            while not self._stop.is_set():
                self.agent.tick()
                if time.time() - last_save > config.SAVE_INTERVAL_S:
                    self.agent.save()
                    last_save = time.time()
                self._stop.wait(config.TICK_INTERVAL_S)
        finally:
            self.agent.save()
            self.kb.close()
            self.client.loop_stop()
            self.client.disconnect()

    def stop(self, *_):
        self._stop.set()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    svc = Service()
    signal.signal(signal.SIGTERM, svc.stop)
    signal.signal(signal.SIGINT, svc.stop)
    svc.run_forever()


if __name__ == "__main__":
    main()
