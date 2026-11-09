# Central Reasoning Agent

One agent that runs the cell. The human states a **need** ("make 20 ABCD,
rejects to waste, urgent"). The agent plans the work, picks robots, runs and
watches every step, handles failures and conveyor problems by itself, and
learns from every outcome with reinforcement learning. It only contacts the
human when it really needs them, and tells them exactly what to do.

It replaces `reasoning_agent.py` **and** `scheduler_service.py` from
[Task-Scheduler-Agent](https://github.com/raghulrajg/Task-Scheduler-Agent),
and supervises the [conveyor_agent](https://github.com/raghulrajg/conveyor_agent)
line. It uses the same MQTT topics and payloads, so the existing
`robot_agent.py` processes and the Opta sketch keep working unchanged.

## What is different from the old reasoning agent

| | Old `reasoning_agent.py` | Central Reasoning Agent |
|---|---|---|
| Input | One prompt becomes one fixed JSON instruction | A need with a quantity, priority and deadline; also commands such as `status`, `pause`, `robot_03 fixed` |
| Planning | None (the scheduler did a fixed decomposition) | Goal becomes a stream of jobs, ordered by priority and earliest deadline, re-planned as robots free up |
| Quantity | One unit per prompt | Keeps producing until N units **pass QC**, and stops with an alert if yield is too low |
| Robot choice | First idle robot | Learned: Thompson-sampling bandit on each robot's success rate and speed |
| Failures | Robot released, task stuck | Detected (failures and silent hangs with learned timeouts), recovered with a Q-learned policy |
| Conveyor | Not connected | NG and invalid-read rates watched; Q-learned line control |
| Human | Gets nothing back | Plan on acceptance, progress on `status`, done report, deadline-risk warning, clear asks when stuck |
| Memory | None | Everything learned is saved in `knowledge.db` and survives restarts |
| LLM | Required (Ollama) | Optional; a rule parser always runs and validates locations so a hallucinated place never reaches a robot |

## How it thinks

```
need (text) ──► GoalParser ──► Goal ──► Planner ──► Jobs (one per unit)
                                                     │
               RobotSkillModel (bandit) ◄── choose robot ──► robots/<id>/<sub>/task
                         ▲                                         │
                         └──── learn from every ack / timeout ◄────┘
                                          │ failure or hang
                                          ▼
                  RecoveryPolicy (Q-learning): RETRY_SAME | WAIT_RETRY | REASSIGN |
                  QUARANTINE_REASSIGN | ROUTE_TO_FAIL | ESCALATE (asks the human)

camera results ──► ConveyorSupervisor (Q-learning): CONTINUE | SLOW_DOWN |
                   RECALIBRATE_CAMERA | PAUSE_AND_ALERT ──► conveyor/command
```

### The learning parts

- **Robot selection (contextual bandit).** For each robot and action the agent
  keeps a Beta posterior of success and a running mean and variance of
  duration. It samples from them to choose the robot with the best expected
  utility (success value minus time). Old evidence fades, so a robot that
  starts to degrade, or comes back repaired, is noticed. The same statistics
  give each robot its own timeout, so a frozen robot is caught in seconds
  instead of minutes.
- **Recovery (Q-learning).** The situation is described as: what happened,
  which action, attempt number, how reliable the robot has been, whether
  another robot exists, and whether the product is already on the robot. The
  reward is +10 when the step finally succeeds, minus time, minus 2 for each
  failed recovery, minus the fleet capacity lost when a robot is quarantined,
  and minus 6 for asking the human.
- **Conveyor control (Q-learning).** Every 20 camera results the agent chooses
  an action. The reward is the NG and invalid rate of the next window minus
  the action's cost. It learns, for example, that many invalid reads means
  recalibrate the camera, while many real NG parts means slow the belt.

### Safety rails (not learned)

- A carrier that already holds the product is never swapped.
- Risky actions (escalate, quarantine, pause the line) are never tried at
  random on real hardware. They are used only when learned to be best, and
  are explored freely in the simulator.
- A step is always escalated after 6 attempts.
- Before any learning, sensible defaults apply: retry or move the work first,
  and ask the human last.

## Results in the simulator

`python3 train.py` trains for 150 simulated shifts on a fleet with a flaky
robot (`robot_03`: 35 % pick failures, 30 % slower), a QC station that
sometimes hangs (`qc_02`), and a conveyor whose camera drifts or whose speed
causes defects. It then runs 30 unseen shifts twice, with no knowledge and
with the trained knowledge, at production exploration (5 %):

```
no knowledge   unit cycle  93.0s   incidents 14.47   escalations 0.07   units lost 0.07   conveyor NG 24.3%   goals met 100%
trained        unit cycle  91.2s   incidents 12.53   escalations 0.07   units lost 0.07   conveyor NG  9.8%   goals met 100%
```

The biggest gain is on the conveyor (NG rate cut by more than half). On the
robots, the trained agent has about 13 % fewer incidents because it stops
giving work to `robot_03` when a better robot is free, and it moves hung
`qc_02` checks to `qc_01`. These numbers come from the simulator's fault
model, so treat them as a sanity check of the learning rather than a promise
for the real line. Real gains depend on how the real robots fail.

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env          # set broker, credentials, Ollama (optional)

python3 -m pytest -q          # 19 tests, no broker needed
python3 train.py              # pre-train in the simulator -> knowledge.db
python3 -m central_agent.service
```

Copy the trained `knowledge.db` to the agent host so it starts with what it
learned in simulation. It then keeps learning from the real fleet and saves
every 30 s and on shutdown.

Talk to it over MQTT:

```bash
mosquitto_pub -h $MQTT_BROKER_HOST -t hmi/user_prompt -m "make 20 ABCD, rejects to waste_area, urgent"
mosquitto_pub -h $MQTT_BROKER_HOST -t hmi/user_prompt -m "status"
mosquitto_sub -h $MQTT_BROKER_HOST -t 'cra/#' -v     # reports, alerts, decisions
```

Things you can say: a need ("make 5 GEAR from manufacturing_1 to package
area, bad ones to waste area within 30 minutes"), `status`, `pause` / `resume`
/ `cancel g-xxxxxx` (or `all`), and `<robot> fixed` after you repair a robot
it asked about.

To run as a service: copy `deploy/central-agent.service` to
`/etc/systemd/system/`, set `User=` and paths, then
`sudo systemctl enable --now central-agent`. Stop `reasoning-agent` and
`task-scheduler` first, because this agent now does both jobs.

## MQTT contract

| Topic | Direction | Payload |
|---|---|---|
| `hmi/user_prompt` | human → agent | plain text, or `{"text": "..."}` |
| `robots/<id>/<subsystem>/task` | agent → robot | same as Task-Scheduler-Agent (`subtask_id`, `action`, `target`, `zone`, ...) |
| `robots/<id>/<subsystem>/status` | robot → agent | `{"subtask_id", "state": "done"\|"failed", "result": {"pass": bool}}` |
| `autonomous/product/Transformation` | conveyor → agent | Opta result JSON (`result`, `valid`, ...) |
| `conveyor/command` | agent → conveyor | `{"command": "continue"\|"slow_down"\|"recalibrate_camera"\|"pause_and_alert", ...}` |
| `cra/reports` | agent → human | plan, replies, `goal_done` |
| `cra/alerts` | agent → human | only when the human is needed |
| `cra/decisions` | agent → log | every decision with its reason |

The Opta deploy sketches only publish today. To let the agent act on the
line, add a subscriber for `conveyor/command` in the sketch. Until then the
commands are advisory.

## Files

| File | Role |
|---|---|
| `central_agent/brain.py` | `CentralAgent`: the decision loop, transport-agnostic |
| `central_agent/goal_parser.py` | Need or command from text (LLM optional, rules always) |
| `central_agent/planner.py` | Goal to jobs, priority and deadline order, ETA |
| `central_agent/learning.py` | `RobotSkillModel` (bandit) and `QLearner` |
| `central_agent/situations.py` | Incident to recovery action, rewards, safety rails |
| `central_agent/conveyor.py` | Conveyor supervisor |
| `central_agent/world.py` | Fleet state (idle, busy, quarantined, needs attention) |
| `central_agent/knowledge.py` | SQLite knowledge base and experience log |
| `central_agent/simulator.py` | Digital twin of fleet and conveyor, with a simulated operator |
| `central_agent/service.py` | MQTT production entry point |
| `train.py` | Offline training and before/after evaluation |
| `fleet.json` | Robots, capabilities, locations, default route |
