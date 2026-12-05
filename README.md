# humanoid2: webcam-driven physics walking for a Unitree G1 (built on humanoid)

> **This is humanoid2**, a copy of [humanoid](https://github.com/mrsssok2/humanoid). Goal: the operator steps forward,
> back, left or right in front of the webcam and the G1 walks that way under real physics (a learned locomotion policy);
> standing still stops it. **Status: planning only, nothing of the physics walking is built or tested yet.** Everything
> below describes what humanoid2 inherited from humanoid (walking there is kinematic).

## Inherited from humanoid
### Real-Time Human-to-Humanoid Motion Retargeting with Voice Control (Unitree G1)

A webcam watches a person, and a simulated Unitree G1 humanoid copies them. This extends my
[MediaPipe prosthetic hand](https://github.com/mrsssok2/robotic_prosthetic_hand) from one hand to the whole body.
MediaPipe Holistic runs on Windows and streams 3-D landmarks over UDP to ROS 2 Jazzy, which retargets them onto the
real G1 joint chains (31 DoF "G1+": arms, waist, hips, legs; the base follows the feet) and drives Gazebo Harmonic.
Typed commands (copy me, play a taught move, stop) are planned by a rule router or a local LLM. **Every motion source
goes through one safety filter, and `stop` always wins.** A second track trained physics-based RL policies in MuJoCo to
balance and imitate motion; the best one (p021M) runs live behind the same filter, with documented failures.
All results below are measured against thresholds written down before each run.

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros&logoColor=white)
![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic-F58113)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0.1-0B5FFF)
![JAX](https://img.shields.io/badge/JAX-0.12.1-A8B9CC)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)

## Tech stack
| Area | What this repo uses |
|---|---|
| Robotics / simulation | ROS 2 Jazzy (Docker image `ros:jazzy-ros-base`), Gazebo Harmonic via `ros_gz` (sim + bridge), ros2_control + `gz_ros2_control`, joint trajectory controllers, `robot_state_publisher`, xacro, RViz 2; Unitree G1 description (BSD-3) extended to 31 DoF ("G1+"); MuJoCo 4.0.1 (RL env and live policy node) |
| Control & planning | Own pure-Python/NumPy cores: URDF forward kinematics + direction-matching IK retargeting, trajectory safety filter (joint limits, speed caps, capsule self-collision), per-tick stop arbiter, kinematic base / gait |
| Perception | MediaPipe 0.10.14 Holistic (body + hands) and OpenCV 4.10 on Windows, streamed over a custom UDP protocol (HMN1, port 9871) |
| AI/ML models & training | MuJoCo Playground 0.2.0 (MJX), Brax 0.14.2 PPO, JAX 0.12.1 (CUDA 12), Flax 0.12.12, Optax 0.2.9, Orbax; ONNX 1.23.2 / JSON export for a NumPy MLP runtime; trained on Colab and rented GPUs (Vast.ai) |
| LLM / agent & voice | Own command graph (guard → rule router or LLM → strict tool validation → act → respond), local LLMs through Ollama (qwen2.5:7b, gemma3:4b; flag off: they failed the DEV thresholds), SQLite teach library; voice = the browser's Web Speech API (dashboard, flag off) |
| Web / UI | Python stdlib `http.server` + one HTML/JS page (canvas stick figure, token in the URL); Gazebo GUI |
| Infra & tooling | Docker + Docker Compose, colcon, Bash scripts, a shared GPU lock (`scripts/gpu_lock.sh`), WSL2 + Windows capture app |
| Testing / evaluation | pytest (host-side, no ROS needed), jsonschema, pre-registered YAML thresholds, held-out test splits, incident log (`docs/incidents/incidents.jsonl`) |

## Demo
<p align="center">
  <img src="docs/media/humanoid_copy_me.gif" alt="G1 humanoid in Gazebo copying a person seen by a webcam, driven from the web dashboard" width="720">
</p>

*Live webcam copy-me of the whole body in Gazebo, run from the web dashboard. The base is placed from the feet
(kinematic: nothing balances), and Gazebo ran at about 28 % of real time in this session.*

<p align="center">
  <img src="docs/media/humanoid_commands.gif" alt="Commands from the dashboard: wave, clap stopped mid-move by STOP, bow" width="720">
</p>

*Typed commands from the dashboard: wave, then clap stopped mid-move by the STOP button, then bow. Shown at 3× speed.*

<p align="center">
  <img src="docs/media/humanoid_teach_replay.gif" alt="Teach mode: record a move, then replay it with play one" width="720">
</p>

*Teach mode: a move is recorded from the webcam and saved as "one", then "play one" replays it through the safety
filter. The saved clip was only 0.2 s long, so the replay is very short.*

## Architecture
```mermaid
flowchart LR
  subgraph Windows
    CAM[Webcam] --> MP[MediaPipe Holistic<br/>body_cam.py]
  end
  MP -- "UDP 9871<br/>latest packet wins" --> BR[UDP bridge<br/>landmark_bridge]
  subgraph ROS2["ROS 2 Jazzy (Docker on WSL2)"]
    BR --> RT[Retarget<br/>arms · waist · hips · legs<br/>base from the feet]
    VO[Typed / voice command] --> RR[Rule router<br/>or LLM planner<br/>strict JSON validator]
    RR --> TOOLS[Tools: copy me · teach / play ·<br/>walk mode · stop]
    RT --> SF[Safety filter<br/>the only path to the robot]
    TOOLS --> SF
    RT -. "RL mode (flag)" .-> POL[Stage-2 policy p021M<br/>MuJoCo physics]
    POL --> SF
    SF --> CT[ros2_control controllers]
  end
  CT --> GZ[Unitree G1+ in Gazebo Harmonic]
```

## One camera frame, end to end
```mermaid
flowchart TD
  F[Webcam frame] --> MPH[MediaPipe Holistic: 33 world landmarks + hands]
  MPH --> MIR{Mirrored frame?}
  MIR -- "yes (unless the unflip flag is on)" --> DROP[Drop it: never retarget swapped sides]
  MIR -- no --> UDP[HMN1 packet over UDP 9871]
  UDP --> LW[Bridge keeps only the latest packet]
  LW --> AX[Convert MediaPipe axes once<br/>to the robot frame x fwd, y left, z up]
  AX --> IK[Direction-matching IK on the real URDF chains<br/>arms, waist, hip sway, legs]
  AX --> BASE[Base pose from the feet: foot lock,<br/>pelvis yaw / roll, jump height]
  IK --> SF
  BASE --> SF
  STOP([stop]) -- "same tick: stop beats every other input" --> SF
  subgraph SF[Safety filter]
    L1[Clamp to joint limits: URDF tightened by safety.yaml]
    L2[Cap joint speed per tick: safety.yaml]
    L3[Capsule self-collision: hold the last safe command]
    L4[Base-pose gate: xy / z / turn speed caps,<br/>roll, yaw and height limits]
    L0[Invalid or stale target: hold the last command]
    L0 --> L1 --> L2 --> L3 --> L4
  end
  SF --> CMD[Trajectory to ros2_control]
  CMD --> G1[G1 moves in Gazebo]
```
All clamp numbers live in one file (`src/humanoid_safety/config/safety.yaml`); a test forbids clamp numbers in code.
`stop` never goes through an LLM.

## Results (measured; thresholds pre-registered)
**Where:** Live = real webcam and person; Gazebo = synthetic landmark stream; Mock = ROS 2 mock hardware or in-process
loop; DEV = development set (used while tuning); Held-out = a set used once, after DEV review.

### Copy-me, teach mode, safety filter, commands
| What | Where | Result | Source |
|---|---|---|---|
| Full-body emulator v1 (knee lift, leg out, squat, steps, occlusion hold, stop) | Gazebo | **11/11**; a 0.3 m step ended 0.06 m from target | [fullbody1](docs/results/data/fullbody1/gazebo/result.json) |
| Full-body v2 (base from the feet, hip shake ≠ walking, jump, twist, pelvis roll) | Mock | **7/7**; 6 s hip shake → net base ≈ 0 m; jump +0.17 m | [fullbody2](docs/results/data/fullbody2/mock/result.json) |
| Full-body v1 from a webcam | Live | Ran end to end: 2828 packets, 0 dropped; capture → ROS p50 65.6 ms, p99 98.7 ms. No labelled pass/fail test | [live4](docs/results/data/live4/launch.log) |
| "Raise left hand" | Live | **FAIL ×2** under the pre-set rule; sides correct; 14.6 fps | [live1](docs/results/data/live1/README.md) |
| Kinematic walking + hand grip | Gazebo | **12/12**; stop zeroes the base command in 2 ms | [walk1](docs/results/data/walk1/gazebo/result.json) |
| Leg-stepping animation + hip sway | Gazebo | **16/17** (0.036 rad from stand after a step; limit 0.03) | [legs1](docs/results/data/legs1/gazebo/result.json) |
| Teach mode (record, save, list, play, rename, refuse unsafe, stop, delete) | Mock / Gazebo | Mock **8/8**; Gazebo run 1 **8/8** (clip slowed to 76 %), run 2 7/8 (clip 2.7 s > 2.6 s) | [mock](docs/results/data/teach1/mock_run8/result.json), [run 1](docs/results/data/teach1/gazebo_run1/result.json), [run 2](docs/results/data/teach1/gazebo/result.json) |
| Safety filter: unsafe trajectories, stop, built-in clips | Gazebo | Both unsafe trajectories rejected, nothing sent; stop settled in 0.01 s (limit 0.5); unsafe teach save refused (knee 2.56 > 2.30 rad) | [day1](docs/results/data/day1/summary.txt) |
| Teach-mode safety refusals (web dashboard session, 2026-12-05) | Live | Two saves refused with the reason shown: waist pitch 0.52 rad > 0.50 limit; elbow 7.2 rad/s > 4.0 rad/s cap. Observed in the session, not a scored test | session observation |
| Command mode, real LLM (text input, mock robot; DEV suite, not held-out) | Host + Ollama | **FAIL**: qwen2.5:7b 29/37, gemma3:4b 25/37 model-only; both: stop never reached a model, 0 unsafe executions, 0 false claims. LLM stays off; the rule router runs | [voice2](docs/results/data/voice2/) |

### RL (MuJoCo / MJX), DEV
| What | Result | Source |
|---|---|---|
| Stage 1 (legs: balance + walking) v4a | falls 1/196 **FAIL**, yaw-rate error 0.225 **FAIL** (limit 0.20), stand drift 0.239 PASS; closed with documented limits | [plan §21](docs/rl_phase2_plan.md) |
| Stage 2 round 1: full 202M run | **FAIL, balance collapse** (completion 0.00–0.33 per category; INC-0066) | [plan §24](docs/rl_phase2_plan.md) |
| Stage 2 round 1: 20M pilot **p021M** (selected) | completion within 0.15 of the best in all 10 categories, stand 0 falls; FAIL root drift 0.555 (target 0.30) and speed caps 0.895 (target 0) | [plan §25](docs/rl_phase2_plan.md) |
| Stage 1 v7 retrain → stage-2 step 0 | **None eligible** (best speed caps 0.879, needed ≤ 0.469) | [summary](docs/results/data/rl_stage2/section27/summary.json) |
| Stage 2 round 2: p021M fine-tuned under the safety gate | **Not adopted**: stopped at the first checkpoint; gate active 0.869 → 0.863 of frames | [plan §29](docs/rl_phase2_plan.md) |
| Stage 2 round 3: + penalty on the raw (pre-gate) target speed | **Not adopted**: stopped by the pre-registered futility rule; raw over-speed 0.863 → 0.851 (needed ≤ 0.820) | [round 3](docs/results/stage2_round3.md) |
| Version A display (p021M in MuJoCo, Gazebo shows it) | **5/5**: RTF 0.987, display joint error p95 0.042 rad | [display_world](docs/results/data/rl_live/display_world/result.json) |
| Version A mock session (40 DEV segments, policy → gate → MuJoCo) | **FAIL**: stop settle 1.1–2.3 s (limit 1.0), dance completion drop 0.183 (limit 0.15); 0 falls after a stop, 0 safety violations | [mock](docs/results/data/rl_live/mock/result_r2_settle_fix.json) |
| Version A webcam dry runs (3 short runs, diagnostic, Live) | Tracking ran once and **fell after ~5.5 s** (gate rate-limited 216/278 targets; INC-0071 open); stop latched every time | [webcam_dryrun](docs/results/data/rl_live/webcam_dryrun/) |

**p021M stays the stage-2 policy** after rounds 2 and 3.

### RL, held-out (one shot each)
| What | Result | Source |
|---|---|---|
| Stage 1 v4a | **FAIL**: falls 3/350, vy error 0.106, yaw-rate error 0.246, stand drift 0.913 | [plan §27](docs/rl_phase2_plan.md) |
| Stage 2 p021M (1337 segments × 3 seeds) | **FAIL on 2 checks**: root drift 0.477 m/10 s (target 0.30), speed caps 0.895 (target 0). PASS: completion 0.85–1.00 in all 10 categories, joint rms 0.175 rad, keypoint 0.071 m, stand 20 s 0 falls | [plan §26](docs/rl_phase2_plan.md) |

## Honest limits
- **Walking is kinematic.** In camera copy-me the base is placed from your feet in a zero-gravity world; nothing
  balances there. Physics-based (RL) walking is future work: the RL policy is not good enough yet (below).
- **The RL policy fails its held-out checks** (drift, speed caps). Live, it fell after ~5.5 s in the one webcam run that
  tracked. Two fine-tuning rounds under the safety gate barely changed the speeds it asks for.
- **Live testing is thin.** Two labelled live tests (upper body), both failed; full-body live sessions are observations.
  Glass-to-joint latency is not measured (no common clock between Windows and ROS).
- **Commands run on the rule router.** The real LLM fails its accuracy thresholds on a DEV suite that is not
  held-out. Voice exists only through the browser's cloud speech service on the dashboard; no local speech-to-text.
- **Simulation only.** Gazebo ran below real time in places (RTF 0.46–0.99). No real robot; no finger joints (grip is
  a 0..1 value).

## Future work
- RL policy that respects the speed caps by design (e.g. action-rate limits in the policy itself, longer training),
  then the version A mock and live tests again.
- Version B: the policy on Gazebo's own physics ([plan](docs/version_b_plan.md)); needs the Gazebo real-time issue fixed first.
- Physics-based walking with an RL policy that passes its held-out checks (today walking is kinematic).
- Local speech-to-text (no cloud) and a held-out command suite; labelled live tests of full-body v2.

## How to run
**Web dashboard (the easiest way to try it):**
```bash
GAZEBO=1 FULL_BODY=1 VOICE=1 scripts/web_ui.sh     # takes the shared GPU lock; prints DASHBOARD_URL http://127.0.0.1:8765/?t=<token>
```
Open the printed link in Chrome or Edge on the same machine. The page shows mode, safety status, joints near a limit,
the last command and a stick figure, plus a chat box (try `wave`, `dance`, `copy me`, `record a move called one`,
`play one`) and the teach library. **STOP and the Esc key go straight to the safety node** (never through the chat or
an LLM). Hold-to-talk uses the browser's speech service: in Chrome, Google's servers. For copy-me, run
`python body_cam.py --camera 0 --host 127.0.0.1` in `windows/` on the same PC and type `copy me`. Without
`GAZEBO=1` it runs on mock hardware (no Gazebo, no GPU lock). Ctrl-C stops everything.

Host tests (no ROS, no GPU):
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-host.txt
.venv/bin/python -m pytest
scripts/fetch_meshes.sh                        # G1 meshes (BSD-3), git-ignored
```
Gazebo checks run in Docker (`docker/ros/`): `scripts/day1_gazebo_checks.sh all`, `scripts/full_body_check.sh`,
`scripts/teach_check.sh` ([docs/day1_runbook.md](docs/day1_runbook.md)). Every Gazebo run takes the shared GPU lock.

**Webcam copy-me with the RL policy (version A):**
1. `scripts/gpu_lock.sh status && docker ps` — the lock must be free and no other container running.
2. `scripts/webcam_net_check.sh` — camera stream check.
3. Windows: `python body_cam.py --camera 0 --host 127.0.0.1` ([windows/](windows/), [docs/bridge.md](docs/bridge.md)); whole body in view.
4. `WALL=1 EVENTS=1 LANDMARKS=1 GUI=false DURATION=120 scripts/rl_webcam_dryrun.sh` — hold still until the legs
   calibrate, then move slowly; a stop is sent 12 s before the end; Ctrl-C releases everything. `LANDMARKS=1` records
   your landmark stream to `rl_runs/` (body data: git-ignored, never committed).

RL training runs only on rented GPUs (`scripts/cloud_run_stage1.sh`, `scripts/cloud_run_stage2.sh`: pre-flight,
measured cost vs a shared ₹1000 cap, two y/N stops).

**Engineering rules:** tests that judge a result are committed before the run; thresholds never change to make a run
pass; every feature is behind a default-off flag (`config/features.yaml`); every root cause goes into
[docs/incidents/incidents.jsonl](docs/incidents/incidents.jsonl). Project rules: [CLAUDE.md](CLAUDE.md).

## Third-party
Unitree G1 URDF / MJCF / meshes: BSD-3-Clause, © Unitree Robotics (`src/humanoid_description/urdf/upstream/`).
CMU mocap is used locally for training; LAFAN1 (CC BY-NC-ND) and HumanML3D / AMASS-derived data or models are never
committed here.
