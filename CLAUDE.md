# humanoid2 — physics walking from the webcam (ROS 2 Jazzy + Gazebo Harmonic)

This is **humanoid2**, a copy of `~/projects/humanoid` (Project 5). Goal: real physics walking driven by the webcam
(operator steps forward / back / left / right -> G1 walks that way; stands still -> G1 stops). Everything else (arm /
upper-body copy-me, safety node as the only publisher, stop always wins, dashboard, teach mode, voice) stays as in humanoid.
`~/projects/humanoid` is a read-only reference: never edit, build in or run anything there.

## Hard rules
1. **Scope:** work only inside `~/projects/humanoid2`. `~/projects/humanoid` is read-only reference (read, never edit,
   build or run there). Never read, write or run anything in `~/projects/gurdy3*`.
2. **Held-out tests first.** Any test that judges a result (accuracy, limits, safety, policy success) is
   committed *before* the code/run it judges. Never edit a held-out test to make a run pass; if a test is
   wrong, fix it in its own commit with a reason in the message, before re-running.
3. **Every new feature behind a default-off flag** in `config/features.yaml` (all `false` on `main`).
   `src/humanoid_bringup/test/test_flags.py` enforces this. Turning a flag on is a deliberate, local act.
4. **One heavy GPU job at a time** (6 GB GPU). Heavy = Gazebo with rendering, Whisper > small, local LLM,
   text-to-motion model, RL training. Check `nvidia-smi` and `docs/gpu_lock.md` before starting one;
   never run two. CPU-only host tests are always fine; long CPU jobs (> 5 min: RL evals / replays / tiny training) are
   NOT: check `scripts/gpu_lock.sh status` + `docker ps` for an active Gazebo run first and run them under `nice -n 19`
   (INC-0055: my CPU replays slowed Gurdy 3.0's sim to 0.19x). Gazebo runs take the shared lock `~/projects/.gpu_lock`
   (`scripts/gpu_lock.sh`, identical copy in every project; never edit it here alone).
5. **Honest limits.** Report measured numbers, not hopes. State what was *not* tested (e.g. "tested on
   synthetic poses only, not a real webcam"). No "works" without a test or a run log to point at.
6. **Safety filter is mandatory.** Every motion source (camera, LLM/text-to-motion, teach replay, dance)
   goes through the trajectory safety filter (today `humanoid_brain/safety.py`; later the `humanoid_safety`
   node), never straight to controllers. `stop` always wins and never depends on the LLM.
8. **No false claims.** The robot says it did something only after the backend confirmed it.
9. **Incident log.** Whenever a root cause is found, append a record to `docs/incidents/incidents.jsonl`:
   {id, date, robot, symptom, logs (paths), root_cause, evidence (exact log lines / timestamps), fix_commit, test_added};
   evidence "partial: ..." when logs are missing. See docs/incidents/README.md.
10. **Process control.** Never use pkill / killall / kill with broad patterns. Only kill exact PIDs you started
   yourself and have just verified with `ps -o pid,ppid,etime,cmd -p PID`. Never touch processes of another project,
   an overnight run, or the GPU lock holder (`scripts/gpu_lock.sh status`); stop our sessions by their own PID / container
   name (`docker rm -f humanoid2_*` only for containers we started; never `humanoid_*`: those belong to ~/projects/humanoid).
7. **Licences:** Unitree descriptions are BSD-3 (keep `LICENSE` + attribution). HumanML3D / AMASS and models
   trained on them (T2M-GPT, MoMask) are **research / non-commercial only** — never ship them in a
   commercial build, never commit their data or weights. Meshes are fetched by
   `scripts/fetch_meshes.sh`, not committed.

## Layout
- `src/humanoid_description` — G1+ (31-DoF): `urdf/upstream/` (unmodified), `urdf/g1_plus.urdf.xacro` (top level,
  fixed base default on) + pieces **generated** by `scripts/gen_description.py` (never hand-edit those). See docs/description.md.
- `src/humanoid_interfaces` — messages (`HumanPose.msg`).
- `src/humanoid_common` — bottom of the package graph (imports no other humanoid package): `flags.py` reader for
  `config/features.yaml`, `clip.py` (Clip), `kinematics.py` (URDFModel), `paths.py` (G1PL_URDF). Old import paths
  (`humanoid_bringup.flags`, `humanoid_brain.motion.clip`, `humanoid_teleop.retarget.kinematics`, `humanoid_safety.paths`)
  are aliases. Dependencies point one way: common ← teleop / safety / control; brain → safety, teleop; bringup → all.
  No cycles (`src/humanoid_common/test/test_package_graph.py`); declare every cross-package import in `package.xml`.
- `src/humanoid_bringup` — launch files only (the top: nothing depends on it).
- `src/humanoid_control` — `config/controllers.yaml` (generated), command arbitration (later), `kinematic_base(_node).py`
  (walking MVP: integrates /humanoid/base/cmd_vel, Gazebo set_pose in a zero-gravity world; nothing balances).
  `gait(_node).py` — KINEMATIC leg stepping animation (flag `walk_leg_animation`) -> safety LegGate -> leg_trajectory_controller.
- `src/humanoid_teleop` — camera mode. `humanoid_teleop/retarget/` is **pure Python + numpy** (no rclpy):
  MediaPipe world landmarks -> joint angles via direction-matching IK on the real URDF chain.
  `humanoid_teleop/bridge/` — HMN1 UDP protocol + latest-wins receiver; `landmark_bridge_node.py` (ROS).
  `walk.py` + `walk_node.py` — KINEMATIC walking MVP (flag `camera_walk_kinematic`): hip image anchor -> walking intent;
  `retarget/hand_grip.py` — hand open/close 0..1 (flag `camera_hand_grip`; G1+ has no finger joints). See docs/walk_hand.md.
  `retarget/sway.py` — operator hip yaw/roll + trunk lean -> waist (flag `camera_hip_sway`; arms retargeted through the
  swayed torso).
  `retarget/legs.py` + `body_follow.py` — KINEMATIC full-body emulator (flag `camera_full_body`): operator legs -> G1+ legs
  (URDF direction matching); v2: base from the FEET (`humanoid_common/foot_lock.py`, run by the safety node on the
  measured legs -> `base_pose_gate.py`), pelvis yaw/roll on the base (`retarget/pelvis.py`), waist = chest vs pelvis,
  jump height; launch `kinematic_walk:=true full_body:=true`. Live sessions are recorded (`scripts/live_record.py`).
  `pose_input.py` — frames flagged `mirrored` (flipped before inference) are dropped unless
  `camera_unflip_mirrored_frames` is on; never retarget swapped sides.
- `windows/` — Windows-side capture app (`body_cam.py`, Python 3.11, mediapipe 0.10.14). See docs/bridge.md.
- `src/humanoid_brain` — `motion/`: Clip, exact voice-edit ops + EditStack, recorder, SQLite library.
  `agent/`: command-mode graph (route → plan → validate → act → respond), tools + strict validation,
  constrained-JSON picker, rule router, FakeLLM, MockRobot, `ollama_llm.py` (real planner, flag `llm_ollama`; Windows Ollama
  reached from WSL via `curl.exe`: heavy GPU job, take the lock and `ollama.exe stop <model>` before releasing it). `safety.py`: trajectory filter (limits,
  speed, capsule self-collision). `t2m.py`: text-to-motion seam + built-in stub. See docs/brain.md.
  `suites/dev_commands.yaml` is the DEV set (not held-out); the user's blind suite stays out of view.
- `src/humanoid_safety` — the LAST gate: `trajectory_filter.py` (limits, speed, capsule self-collision),
  `stream_gate.py`, `tracker.py`, `arbiter.py` (per-tick inbox: stop beats every other input of its tick),
  `safety_node.py` (only publisher to the controller and of `/humanoid/base/cmd_vel`, via `base_gate.py`). See docs/ros_layer.md.
  **All speed/joint clamps live in `src/humanoid_safety/config/safety.yaml`** (tighten-only overrides); no clamp
  numbers in code (enforced by `test_safety_config.py`).
- `src/humanoid_rl` — RL phase 2 PREP (flag `rl_balance_policy`; no ROS, CPU tests): `mjcf.py` (G1+ MJCF generator ->
  `src/humanoid_description/mjcf/g1_plus.xml`, generated by `scripts/gen_mjcf.py`, limits = safety.yaml), `env.py` (CPU env
  skeleton), `mocap/` (BVH -> G1+ clip via our retargeting), `runtime/mlp.py` (numpy-free), `export.py` (JSON / ONNX).
  Training = Colab / RunPod only (`notebooks/rl_phase2_colab.ipynb`, `scripts/runpod_train.sh`), never the shared GPU.
  Mocap data lives in `data/mocap/` (git-ignored): never commit data, retargeted clips or weights derived from LAFAN1
  (CC BY-NC-ND). See docs/rl_phase2_plan.md; thresholds pre-registered in docs/rl_phase2_thresholds.yaml.
- `docker/ros/Dockerfile` + `compose.yaml` — image `humanoid2/ros:jazzy`, compose project `humanoid2`, ROS_DOMAIN_ID 44 (never reuse/modify the humanoid or gurdy images; `test_docker_names.py`).
  `scripts/day1_gazebo_checks.sh all` — day-1 checks (one command; see `docs/day1_runbook.md`), thresholds
  pre-registered in `docs/day1_thresholds.yaml`.
- `third_party/` — git-ignored clones of upstream repos (sparse).
- `docs/plan.md` — stages, risks, prior work. `docs/model_choice.md` — why G1+.

## humanoid2 status (2026-12-05)
- S0 (Unitree unitree_rl_gym G1 motion.pt, BSD-3, fetched by `scripts/fetch_unitree_policy.sh`, never committed;
  NumPy port `humanoid_rl/unitree/`, parity 8.2e-7): held-out gate (docs/walk_policy_thresholds.yaml, f40e95b) **FAIL**
  on G1+: arms still 0/50 falls but leg gate changes 96 % of targets, no stop, stand drift 3.4 m; arms moving 105/125 falls
  (INC-0072 kinematic leg caps rate-limit the policy; INC-0073 compliant G1+ upper body vs Unitree's rigid torso).
  walk_heldout.yaml is SPENT (used by S0). (a) v4a on the spent set, leg profile rl_walk_policy_legs: stable (falls
  0/50, 1/125, 0/100; clamp ~1 %) but tracking FAIL (no sidestep: left +0.003 / right 0.000 m/s; fwd 0.16 for 0.3; backward
  keeps going after stop); also under-walks on its own model in CPU MuJoCo (backend gap vs runner not separated).
  Leg caps for the walking policy: safety.yaml `rl_walk_policy_legs` = G1+ URDF actuator limits (INC-0074); kinematic
  `legs` caps unchanged. S3 built (host tests only, no ROS run): `humanoid_safety/walk_policy_gate.py` + safety-node wiring
  (flag rl_walk_policy: walk intent -> cmd_vel, wz 0, stop wins + latched; policy leg targets never cut off except a fall).
  Target path S0 -> S3 -> S4 -> S6 (S5 optional; S2 Vast only with the user's OK). S4 caption: "physics in MuJoCo, Gazebo as viewer".
  S2 PREPARED, not run (approved up to Rs 300 on Vast): model `humanoid_rl/walkmodel.py` (= S2 training = S2 gate = S4
  physics), env `train/g1plus_walk_env.py` variant w1, box `scripts/cloud_run_walk.sh` (needs a push to origin first),
  selection on `eval/walk_dev.yaml` (DEV), score ONCE on `eval/walk_heldout_v2.yaml` (independent author; brief
  docs/walk_heldout_v2_brief.md; not written yet). Thresholds: docs/walk_policy_thresholds.yaml `s2:` addendum.
  Runs 2 / 3 DEV FAIL (INC-0080/0081); spend Rs 920 of 1000. Run-3 CPU analysis: randomised falls = DEV action latency
  absent in training (INC-0082); arm mode fixed per env by Brax autoreset (INC-0083); stop with moving arms = balance
  limit under fast arms, no evidence-backed fix (INC-0084, documented limit). Variant w3 (heading input, latency 0.5,
  arm re-draw per episode) built + CPU-tested, run 4 proposed (plan "S2 run 4 PROPOSAL"), NOT run.

## Status (2026-11-29; details and sources in README "Results") — inherited from humanoid
- Gazebo: full-body v1 11/11, kinematic walking 12/12, leg animation 16/17, teach run 1 8/8 (clip slowed to 76 %, INC-0040 open).
- Mock: full-body v2 7/7, teach 8/8 at full speed. Live webcam: full-body v1 observed, no labelled live test of v2.
- Gazebo teach run 2: 7/8 (clip 2.7 s > 2.6); teach frames stamped in sim time (RTF 0.86) = part of INC-0040 (INC-0043).
- Real LLM (text, mock robot), tight grammar (no stop for the model, name XOR description, real edit args): FAIL for
  qwen2.5:7b (benign 26/32, model-only 29/37) and gemma3:4b (24/32, model-only 25/37); stop never reached a model;
  semantic errors now execute instead of falling back (INC-0044). `llm_ollama` stays off. No speech-to-text yet.
  INC-0044 fixed in code (`agent/reconcile.py`); verified by replay only; real-model re-run pending.
- RL phase 2 (flag `rl_balance_policy`, off): stage 1 = legs-only balance + walking under upper-body disturbances
  (Colab T4 smoke measured 18,951 steps/s -> 200M steps ~3.1 h, Rs 0; full run on Colab free next). Stage 2 = full-body
  imitation of a CMU motion set (src/humanoid_rl/eval/stage2_motion_set.yaml, held-out split; thresholds `stage2:`
  pre-registered), warm-started from stage 1, curriculum easy -> hard; env/trainer NOT built yet. Budget: SHARED cloud
  cap Rs 1000; Colab free first; RunPod A100 speed test and ONE 3-5 h full run only with the user's OK for a rupee
  amount (scripts/runpod_train.sh refuses otherwise). Keep speed caps (slow clips); live in MuJoCo; Gazebo = kinematic
  demo. Walking is kinematic today.
  Stage-1 v1 held-out FAIL (INC-0047/0050); v2 (Colab, fine-tuned) DEV 4/6: wz 0.263 + stand drift 0.74 still FAIL.
  Causes (INC-0052..0054): steady under-turn + gait yaw wobble; reset-shove recovery + slow walk-off. Stand drift now scored from rest (INC-0056,
  user decision; plan section 15 re-scores v1/v2 under both definitions: verdicts unchanged). v3 (Colab) DEV FAIL: falls 2/196, wz 0.237,
  drift 0.471 (INC-0057..0060: foot-foot contact termination, saturated heading reward + L1 hip cost hypothesis, wobble
  cost negligible, foot sliding). v4a/b/c ladder + pilot sweep / quick DEV probe / early stop (plan section 18);
  v4 sweep (Vast 4090, ~$0.49) DEV FAIL: v4a full falls 1, wz 0.225, drift 0.239 PASS; wz = broadband pelvis yaw oscillation, not turning (INC-0061..0063); v5 gate FAIL (wobble tracks stepping, not action chatter / solver / arms; INC-0064); stage 1 CLOSED on v4a with documented limits (user, option C; plan section 21: wz FAIL, in-place turn dead zone). Stage 2 plan + DEV set + tests first: plan section 22. DEV only; cloud: scripts/cloud_run_stage1.sh (pre-flight, measured cost vs cap, DEV only by default).

## Host workflow (no ROS needed)
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-host.txt
.venv/bin/python -m pytest            # runs every package's pure-Python tests
```
ROS-dependent code must import `rclpy` only in `*_node.py` files so the cores stay host-testable
(enforced by `src/humanoid_bringup/test/test_static_ros_layer.py`).

## Conventions
- Robot frame: x forward, y left, z up (REP-103). Angles in radians internally, degrees only in logs/docs.
- MediaPipe world landmarks (x right-in-image = subject's left, y down, z toward camera negative) are
  converted once in `retarget/landmarks.py`; nothing else touches raw MediaPipe axes.
- UDP ports: 9871 = humanoid landmark bridge (9870 belongs to the prosthetic-hand project).
- Never modify `~/projects/robotic_prosthetic_hand` (read-only reference for the Windows bridge pattern).
- Remote: `origin` = github.com/mrsssok2/humanoid2. Commit locally; push only when asked.
