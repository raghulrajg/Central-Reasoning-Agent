import logging
import random

from central_agent.conveyor import ConveyorSupervisor
from central_agent.goal_parser import GoalParser
from central_agent.knowledge import KnowledgeBase
from central_agent.learning import QLearner, RobotSkillModel
from central_agent.simulator import Simulator, load_fleet

logging.basicConfig(level=logging.ERROR)

FLEET = load_fleet("fleet.json")
PERFECT = {r["id"]: {"fail": {}, "speed": 1.0, "hang": 0.0} for r in FLEET["robots"]}


def perfect_sim(seed=0, profiles=None, **kw):
    return Simulator(FLEET, profiles=profiles or PERFECT, seed=seed, base_fail=0.0, **kw)


# ------------------------------------------------------------- understanding
class TestGoalParser:
    p = GoalParser(FLEET["locations"], FLEET["defaults"])

    def test_full_need(self):
        kind, g = self.p.parse(
            "Make 20 ABCD from manufacturing_1, deliver to package_area, rejects to waste_area, urgent", 0)
        assert kind == "goal"
        assert (g.product, g.quantity, g.priority) == ("ABCD", 20, 3)
        assert (g.source, g.success_dest, g.fail_dest) == ("manufacturing_1", "package_area", "waste_area")

    def test_minimal_need_uses_defaults(self):
        kind, g = self.p.parse("need 5 units of widget", 0)
        assert kind == "goal" and g.product == "widget" and g.quantity == 5
        assert g.source == "manufacturing_1" and g.qc_zone == "quality_station"

    def test_deadline_and_spaces_in_location(self):
        kind, g = self.p.parse("make 3 XY12 within 10 minutes, bad ones to waste area", 100)
        assert g.deadline == 100 + 600 and g.fail_dest == "waste_area" and g.quantity == 3

    def test_commands(self):
        assert self.p.parse("status", 0) == ("command", {"cmd": "status"})
        assert self.p.parse("robot_03 fixed", 0)[1] == {"cmd": "robot_ok", "robot_id": "robot_03"}
        assert self.p.parse("pause", 0)[1]["cmd"] == "pause"

    def test_unclear(self):
        assert self.p.parse("do something", 0)[0] == "unclear"


# ------------------------------------------------------------------ learning
def test_bandit_learns_to_prefer_reliable_robot():
    m = RobotSkillModel(random.Random(1))
    for _ in range(40):
        m.update("good", "pick", True, 8.0)
        m.update("bad", "pick", random.random() < 0.4, 8.0)
    wins = sum(m.choose(["good", "bad"], ["pick"])[0] == "good" for _ in range(200))
    assert wins > 180


def test_bandit_learns_timeouts():
    m = RobotSkillModel()
    assert m.timeout("r", "pick") >= 30  # generous before data
    for _ in range(20):
        m.update("r", "pick", True, 8.0)
    assert 5 <= m.timeout("r", "pick") <= 20


def test_qlearner_converges_to_better_action():
    q = QLearner("t", ["A", "B"], rng=random.Random(0), epsilon=0.3)
    for _ in range(300):
        a, _ = q.select("s", ["A", "B"])
        q.update("s", a, 1.0 if a == "B" else -1.0)
    assert q.best("s", ["A", "B"]) == "B"


def test_risky_actions_not_explored_in_production():
    q = QLearner("t", ["SAFE", "ESCALATE"], rng=random.Random(0), epsilon=1.0,
                 priors={"SAFE": 1, "ESCALATE": -5}, risky={"ESCALATE"})
    q.exploration_cap = 1.0
    assert all(q.select("s", ["SAFE", "ESCALATE"])[0] == "SAFE" for _ in range(100))


# --------------------------------------------------------------- end to end
def test_goal_completes_and_payload_matches_robot_agent_contract():
    sim = perfect_sim()
    agent = sim.make_agent()
    reply = agent.handle_prompt("make 6 ABCD")
    assert "6 good ABCD" in reply
    sim.run(until=5000)
    goal = next(iter(agent.goals.values()))
    assert goal.status == "done" and goal.passed >= 6
    tasks = [p for _, t, p in sim.published if t.endswith("/task")]
    assert tasks
    for p in tasks:  # fields robot_agent.execute_task() relies on
        assert {"subtask_id", "action", "target", "zone"} <= p.keys()
    assert any(r.get("kind") == "goal_done" for r in sim.reports)
    assert all(r.status == "idle" for r in agent.fleet.robots.values())


def test_carrier_is_sticky_for_whole_job():
    sim = perfect_sim()
    agent = sim.make_agent()
    agent.handle_prompt("make 4 ABCD")
    sim.run(until=5000)
    for job in agent.jobs.values():
        carriers = {s.robot_id for s in job.live_steps() if s.group == "carrier" and s.robot_id}
        assert carriers == {job.carrier_robot}


def test_stale_ack_is_ignored():
    sim = perfect_sim()
    agent = sim.make_agent()
    agent.handle_prompt("make 1 ABCD")
    agent.on_robot_status("robot_01", "amr", {"subtask_id": "nope.a1", "state": "done"})
    assert agent.metrics["steps_ok"] == 0


def test_hung_robot_is_detected_and_work_recovers():
    profiles = dict(PERFECT)
    profiles["qc_02"] = {"fail": {}, "speed": 1.0, "hang": 1.0}  # never answers
    sim = perfect_sim(seed=3, profiles=profiles)
    agent = sim.make_agent()
    agent.handle_prompt("make 8 ABCD")
    sim.run(until=20000)
    assert agent.metrics["timeouts"] >= 1
    assert next(iter(agent.goals.values())).status == "done"


def test_escalation_reaches_human_and_fix_restores_robot():
    profiles = dict(PERFECT)
    for r in ("robot_01", "robot_02", "robot_03", "robot_04"):
        profiles[r] = {"fail": {"place": 1.0}, "speed": 1.0, "hang": 0.0}  # cannot place
    sim = perfect_sim(seed=5, profiles=profiles, human_delay_s=60)
    agent = sim.make_agent(explore=False)
    agent.handle_prompt("make 1 ABCD")
    sim.run(until=3000, stop_when_idle=False)
    assert agent.metrics["escalations"] >= 1
    assert any("I need help" in a for a in sim.alerts)
    assert any("back in service" in d["reason"] for d in agent.decisions)  # simulated human replied


def test_urgent_goal_gets_robots_first():
    sim = perfect_sim()
    agent = sim.make_agent()
    agent.handle_prompt("make 20 LOW")
    sim.run(until=30, stop_when_idle=False)
    agent.handle_prompt("make 2 HOT urgent")
    sim.run(until=20000)
    low, hot = list(agent.goals.values())
    assert hot.finished_at < low.finished_at


def test_deadline_risk_is_flagged_and_goal_promoted():
    sim = perfect_sim()
    agent = sim.make_agent()
    agent.handle_prompt("make 40 ABCD within 2 minutes")
    sim.run(until=5, stop_when_idle=False)
    goal = next(iter(agent.goals.values()))
    assert goal.priority == 3
    assert any("at risk" in a for a in sim.alerts)


def test_pause_and_resume():
    sim = perfect_sim()
    agent = sim.make_agent()
    agent.handle_prompt("make 10 ABCD")
    started = next(iter(agent.goals.values())).started_units
    agent.handle_prompt("pause")
    sim.run(until=2000, stop_when_idle=False)
    goal = next(iter(agent.goals.values()))
    assert goal.started_units == started and goal.status == "paused"
    agent.handle_prompt("resume")
    sim.run(until=20000)
    assert goal.status == "done"


def test_knowledge_persists(tmp_path):
    path = str(tmp_path / "k.db")
    sim = Simulator(FLEET, seed=1)
    agent = sim.make_agent(kb=KnowledgeBase(path))
    agent.handle_prompt("make 10 ABCD")
    sim.run(until=20000)
    agent.save()
    before = agent.skills.stats
    sim2 = Simulator(FLEET, seed=2)
    agent2 = sim2.make_agent(kb=KnowledgeBase(path))
    assert agent2.skills.stats == before and before


def test_conveyor_learns_to_recalibrate_drifting_camera():
    sup = ConveyorSupervisor(random.Random(0))
    rng = random.Random(0)
    drifting = True
    for _ in range(4000):
        valid = rng.random() > (0.45 if drifting else 0.01)
        decision = sup.on_result({"result": "OK", "valid": valid})
        if decision:
            if decision["command"] == "recalibrate_camera":
                drifting = False
            elif rng.random() < 0.3:
                drifting = True  # drift keeps coming back
    assert sup.learner.best("ng0|inv3|flat", sup.learner.actions) == "RECALIBRATE_CAMERA"


# ------------------------------------------------------------- LLM reasoning
class StubReasoner:
    """Stands in for Claude / Ollama in tests."""
    last_backend = "stub"

    def __init__(self, action=None, understand=None, delay=0.0):
        self.action, self._understand, self.delay = action, understand, delay
        self.decisions = []

    def understand(self, text, locations, defaults, context):
        return self._understand

    def decide(self, situation, allowed, help_text, advice):
        import time
        time.sleep(self.delay)
        self.decisions.append((situation, list(allowed), advice))
        if callable(self.action):
            return self.action(allowed)
        return {"action": self.action, "reason": "stub", "message_to_human": None} if self.action else None


def flaky_pick_sim(**kw):
    profiles = dict(PERFECT)
    for r in ("robot_01", "robot_02", "robot_03", "robot_04"):
        profiles[r] = {"fail": {"pick": 0.5}, "speed": 1.0, "hang": 0.0}
    return perfect_sim(seed=11, profiles=profiles, **kw)


def test_llm_decides_recovery_and_rl_learns_from_it():
    reasoner = StubReasoner(action=lambda allowed: {
        "action": "WAIT_RETRY" if "WAIT_RETRY" in allowed else allowed[0], "reason": "llm says wait",
        "message_to_human": None})
    sim = flaky_pick_sim()
    agent = sim.make_agent(reasoner=reasoner)
    agent.handle_prompt("make 4 ABCD")
    sim.run(until=20000)
    recs = [d for d in agent.decisions if d["kind"] == "recovery"]
    assert recs and all(d["decided_by"] == "llm:stub" for d in recs)
    situation, allowed, advice = reasoner.decisions[0]
    assert "pick" in situation and "expected value" in advice  # RL advice was given
    learned = agent.recovery.learner.n
    assert any(n.get("WAIT_RETRY") for n in learned.values())  # RL learned from the LLM's choice
    assert next(iter(agent.goals.values())).status == "done"


def test_invalid_or_missing_llm_answer_falls_back_to_rl():
    sim = flaky_pick_sim()
    agent = sim.make_agent(reasoner=StubReasoner(action=None))
    agent.handle_prompt("make 3 ABCD")
    sim.run(until=20000)
    recs = [d for d in agent.decisions if d["kind"] == "recovery"]
    assert recs and all(d["decided_by"] == "rl" for d in recs)
    assert next(iter(agent.goals.values())).status == "done"


def test_llm_understands_question_and_hallucinated_location_is_ignored():
    sim = perfect_sim()
    q = sim.make_agent(reasoner=StubReasoner(understand={"kind": "question", "reply": "All good."}))
    assert q.handle_prompt("how is the line doing?") == "All good."
    llm_goal = {"kind": "goal", "product": "ABCD", "quantity": 3, "source": "mars_base",
                "quality_check": None, "success_dest": None, "fail_dest": None, "priority": 2,
                "deadline_minutes": None, "command": None, "target": None, "reply": "ok"}
    agent = perfect_sim().make_agent(reasoner=StubReasoner(understand=llm_goal))
    agent.handle_prompt("three ABCD soonish please")
    g = next(iter(agent.goals.values()))
    assert (g.quantity, g.priority, g.source) == (3, 2, "manufacturing_1")


def test_slow_llm_times_out_to_rl_and_late_answer_is_ignored():
    import threading
    from central_agent.brain import CentralAgent
    from central_agent.world import Fleet
    from central_agent.models import Incident

    now = [0.0]
    published = []
    gate = threading.Event()

    class Blocking(StubReasoner):
        def decide(self, *a):
            gate.wait(5)
            return {"action": "ESCALATE", "reason": "late", "message_to_human": None}

    agent = CentralAgent(Fleet.from_dict(FLEET), publish=lambda t, p: published.append((t, p)),
                         clock=lambda: now[0], reasoner=Blocking(), llm_async=True)
    agent.handle_prompt("make 1 ABCD")
    job = next(iter(agent.jobs.values()))
    step = job.steps[job.order[0]]
    agent.inflight.clear()
    agent._incident(Incident("step_failed", job.job_id, step.step_id, step.robot_id, "", 0), job, step, 0)
    assert step.state == "deciding"
    now[0] = 1000.0
    agent.tick()  # deadline passed -> RL decides
    rec = [d for d in agent.decisions if d["kind"] == "recovery"]
    assert rec and rec[-1]["decided_by"] == "rl"
    gate.set()
    agent._pool.shutdown(wait=True)
    assert job.state == "active"  # the late ESCALATE was ignored
