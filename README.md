# Central Reasoning Agent

One agent that runs the cell. The human states a **need** ("make 20 ABCD,
rejects to waste, urgent"). The agent plans the work, picks robots, runs and
watches every step, handles failures and conveyor problems by itself, and
gets better from every outcome. It only contacts the human when it really
needs them, and tells them exactly what to do.

**An LLM is the brain; reinforcement learning is its experience.** RL alone
only knows situations it was trained on, so it can't be trusted on its own
in real time. Here a local LLM (Qwen3 on your own Ollama server, so nothing
leaves the plant) understands every need and decides every problem from the
live facts, and the RL hands it statistics from past outcomes as advice. The
RL keeps learning from whatever was decided, and decides instantly by
itself if no LLM answers in time.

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
| LLM | One Ollama call to fill a fixed JSON | Main reasoner for needs, questions and problems (local Qwen3 via Ollama), advised by RL; every answer validated; RL and rules take over if it fails or is slow |

## How it thinks

```
need / question (text) ──► LLM + rule parser ──► Goal ──► Planner ──► Jobs (one per unit)
                                                                       │
            RobotSkillModel (bandit, instant) ◄── choose robot ──► robots/<id>/<sub>/task
                      ▲                                                  │
                      └──────── learn from every ack / timeout ◄─────────┘
                                          │ failure or hang
                                          ▼
     situation + RL advice ──► LLM decides ──► validated action ──► applied
     (RL decides alone if the LLM is down, wrong or slower than 20 s; RL learns from every outcome)
         RETRY_SAME | WAIT_RETRY | REASSIGN | QUARANTINE_REASSIGN | ROUTE_TO_FAIL | ESCALATE

camera results ──► same pattern ──► CONTINUE | SLOW_DOWN | RECALIBRATE_CAMERA | PAUSE_AND_ALERT
```

### The LLM: local Qwen3 on Ollama

Everything runs locally through Ollama: no internet, no cloud, no per-call
cost. The default is **Qwen3 14B** (`qwen3:14b`), which replaces the
`llama3:8b` the old agent used. Qwen3 is much better at following a JSON
schema and at multi-step reasoning, which is what this agent needs.

Pick the size that fits the GPU on the Ollama server (sizes are approximate,
for the default 4-bit builds):

| GPU memory | Model | Notes |
|---|---|---|
| 8 GB | `qwen3:8b` | Works, weakest judgement on unusual problems |
| 12-16 GB | **`qwen3:14b`** (default) | Best balance of quality and speed |
| 24 GB+ | `qwen3:32b` | Best quality, slower answers |
| 24 GB+ | `qwen3:30b-a3b` | Near-32B quality, much faster (mixture of experts) |

```bash
ollama pull qwen3:14b          # on 172.16.13.90
```

Settings in `.env`: `OLLAMA_HOST`, `OLLAMA_MODEL`, `OLLAMA_THINK` (Qwen3's
thinking mode: better on hard cases, several times slower; off by default),
`OLLAMA_KEEP_ALIVE` (keeps the model in memory, so there's no load delay;
the agent also loads it at start-up), and `LLM_DECISION_TIMEOUT_S`. Set
`LLM_BACKEND=none` to run on RL and rules only.

If the Ollama server is down or answers too slowly, RL and rules decide
instantly, so the line keeps running. Robot selection and timeouts deliberately
stay with the learned skill model, because they happen many times a minute
and must be instant.

What the LLM does:
- **Understands the human**: needs in free wording, questions ("why is goal
  g-1 slow?") answered from live state, and commands. Locations it returns
  are checked against `fleet.json`.
- **Decides recoveries**: it sees the incident, the job and goal, whether the
  product is on the robot, the fleet, the allowed actions, and the RL advice
  ("RETRY_SAME has expected value 8.4 from 184 past cases; robot_03 succeeds
  at pick 67 % of the time"). Only allowed actions are accepted.
- **Decides conveyor actions** every 20 camera results, the same way.
- Every decision is logged on `cra/decisions` with who decided (`llm:ollama`
  or `rl`) and what RL suggested.

### The learning parts

- **Robot selection (contextual bandit).** For each robot and action the agent
  keeps a Beta posterior of success and a running mean and variance of
  duration. It samples from them to choose the robot with the best expected
  utility (success value minus time). Old evidence fades, so a robot that
  starts to degrade, or comes back repaired, is noticed. The same statistics
  give each robot its own timeout, so a frozen robot is caught in seconds
  instead of minutes.
- **Recovery (Q-learning).** Advises the LLM, learns from its choices, and
  decides alone when no LLM answers. The situation is described as: what happened,
  which action, attempt number, how reliable the robot has been, whether
  another robot exists, and whether the product is already on the robot. The
  reward is +10 when the step finally succeeds, minus time, minus 2 for each
  failed recovery, minus the fleet capacity lost when a robot is quarantined,
  and minus 6 for asking the human.
- **Conveyor control (Q-learning).** Same role as recovery. Every 20 camera
  results an action is chosen. The reward is the NG and invalid rate of the next window minus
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

## Results in the simulator (RL part)

These numbers measure the RL alone, because the simulator runs without an
LLM. `python3 train.py` trains for 150 simulated shifts on a fleet with a flaky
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
cp .env.example .env          # set broker and Ollama host/model

python3 -m pytest -q          # 23 tests, no broker or LLM needed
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
| `central_agent/llm.py` | LLM reasoner: local Ollama backend, JSON schemas, validation |
| `central_agent/goal_parser.py` | Need, question or command from text (LLM first, rules always) |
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
