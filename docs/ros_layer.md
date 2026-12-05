# ROS 2 layer (written 2026-11-27, NOT built or run)

```
Windows body_cam.py ─UDP 9871─▶ landmark_bridge ─/humanoid/human_pose─▶ teleop_node ─/humanoid/teleop/target─┐
/humanoid/text ─▶ brain_node (Agent + RosRobot) ─/humanoid/cmd/brain (JointTrajectory, frame_id task:<id>)──┤
                         ▲  /humanoid/mode_request ─▶ mode_manager ─/humanoid/mode (latched)─▶ safety_node ◀─┘
                         └──── /humanoid/safety/events (accepted / rejected / done / aborted / cancelled) ◀─┤
/humanoid/stop (anyone) ─────────────────────────────────────────────────────────────────▶ safety_node, mode_manager
safety_node ─▶ /upper_body_trajectory_controller/joint_trajectory ─▶ JTC ─▶ gz_ros2_control | mock_components
```
The **safety node is the only publisher to the controller**. Modes: `idle` (nothing moves; the start mode
and the mode after any stop), `camera` / `teach` (the teleop stream is gated by `StreamGate`: clamp,
rate-limit, hold on collision/stale/invalid), `command` (brain trajectories, fully checked by
`TrajectoryFilter.prepare` from the *measured* pose; `done` only when `TrajectoryTracker` sees the joints arrive).

| node | package / executable | key parameters | flag |
|---|---|---|---|
| landmark_bridge | humanoid_teleop / landmark_bridge | port 9871, stale_timeout 0.5, ack_every 30 | camera_mode |
| teleop_node | humanoid_teleop / teleop_node | urdf_path, min_cutoff 1.0, beta 0.3, min_visibility 0.5 | camera_mode (+ camera_* options) |
| brain_node | humanoid_brain / brain_node | library_path ~/.humanoid/moves.db, confirm_timeout_s 3.0, llm none | command_mode, teach_mode, voice_editing |
| mode_manager | humanoid_control / mode_manager_node | initial_mode idle | per mode |
| safety_node | humanoid_safety / safety_node | rate_hz 50, stale_timeout 0.3, done_tolerance 0.05, settle_s 1.5, safety_config (config/safety.yaml) | — (always on) |

Launch: `ros2 launch humanoid_bringup sim.launch.py [gui:=true] [mock:=true] [fixed_base:=true] [rviz:=true]
[teleop:=false] [brain:=false] [bridge:=false] [flags_file:=...]`. In Gazebo it runs `gz_sim` (server only unless
gui), spawns from `/robot_description`, bridges `/clock`, and starts the spawners after the spawn exits. With
mock it runs `ros2_control_node` + spawners and no Gazebo. Only `upper_body_trajectory_controller` is active;
the position controller is loaded inactive, because both claim the same 19 joints. Streaming = single-point
trajectories (`allow_nonzero_velocity_at_trajectory_end: true`).

No false claims, end to end: the brain's `RosRobot` reports a motion done only on the safety node's `done`
event. That event needs the time elapsed **and** `/joint_states` within 0.05 rad of the final point. No event
before duration + 3 s means "failed: no confirmation". A mode counts as changed only when `/humanoid/mode`
says so. A stop phrase triggers `/humanoid/stop` straight from the subscription callback, even while the
agent thread waits.

Review fix before any run: the mode manager first published `/humanoid/stop` on mode switches. It would have
received its own stop and dropped to idle, and the safety node could have seen the new mode before the stop
and stayed blocked. It now relies on the safety node's cancel-and-hold on every mode change.

## Image
`docker/ros/Dockerfile` → `humanoid2/ros:jazzy` (separate from the Gurdy images). Size/time estimates are in
docker/README.md: ~4.5–5.5 GB, ~10–25 min, not measured. `compose.yaml`: services `sim` (WSLg/d3d12, UDP
9871 published) and `mock` (no GPU), `ROS_DOMAIN_ID=43`, LOCALHOST discovery, 6 GB memory limit.

## Day 1 (`scripts/day1_gazebo_checks.sh all`, thresholds pre-registered in `docs/day1_thresholds.yaml`)
| step | what | PASS if |
|---|---|---|
| 01_build [gate] | colcon build, xacro fixed/floating/mock, check_urdf, HumanPose generated | all succeed |
| 02_unit_in_image | full pytest suite in the image (Python 3.12, numpy 1.26) | 0 failed |
| 03_mock_hw [gate] | mock hardware: controllers active, all 6 built-in clips via /humanoid/text | outcome done + tracking thresholds |
| 04_spawn [gate] | Gazebo, fixed pelvis, controllers active, robot holds still | max \|q\| ≤ 0.02 rad over 2 s |
| 05_builtin_clips | 6 clips, joint_states vs commanded trajectory (best lag removed) | rms ≤ 2°, max ≤ 6°, lag ≤ 0.15 s |
| 06_pose_stream | 20 s synthetic HMN1 stream → bridge → teleop → gate → JTC | latency p95 ≤ 100 ms, rms ≤ 4°, gate ok ≥ 80 % |
| 07_safety_gate | hand-into-chest and neck 2π trajectories straight to /humanoid/cmd/brain | rejected with the right rule ≤ 2 s, no controller msg |
| 08_stop | /humanoid/stop 1.5 s into the dance | cancelled event, speeds < 0.05 rad/s within 0.5 s |
| 09_rtf | `gz topic /stats` | mean RTF ≥ 0.8 |

The probe logic (`scripts/day1_probe.py`) uses the host-tested `humanoid_control.metrics`. The stream
latency is target→command (measured by the safety node) + 15 ms of simulated capture. The capture→bridge
hop is not observable without a real camera.

## Host-tested today (no ROS)
StreamGate, TrajectoryTracker, convert, ModeManager, metrics, RosRobot (incl. agent integration: confirmed /
unconfirmed / rejected / mode not confirmed / stop / teach), plus static checks: launch args ⊆ xacro args,
nodes compile, no `rclpy` outside `*_node.py`, entry points, Dockerfile packages, compose services/ports,
day-1 script steps and thresholds. **204 host tests pass.**

## Expected first-day problems (honest guesses, in the order I'd check)
1. `gz_ros2_control` with a URDF `world` link + fixed joint: should weld the pelvis, but it's unverified.
2. `package://` meshes in Gazebo: depends on `GZ_SIM_RESOURCE_PATH` = share parent (set in the launch).
3. JTC streaming at 50 Hz with single points may jitter. The fallback is to activate
   `upper_body_position_controller` for camera mode (switch controllers on a mode change).
4. Python 3.12 / numpy 1.26 in the image vs 3.14 / 2.x on the host: step 02 exists for this.
5. `humanoid_common.flags` default path in an installed workspace: covered by `HUMANOID_FLAGS` (compose +
   launch), but other entry points may forget it.
6. Sim time vs wall time: stale checks and latency use the node clock (sim time in Gazebo). With RTF < 1
   these numbers stretch.

Same-tick rule (2026-11-27, before any run): the safety node's mode/brain/target callbacks only push into
`humanoid_safety.arbiter.TickInbox`; `_tick` drains it once. A stop in a tick vetoes every other input of that tick
(mode changes ignored, brain trajectories rejected "stopped", target dropped), in any arrival order; only a mode
message in a later tick unblocks. `/humanoid/stop` still acts immediately in its own callback. Cost: a brain motion
starts up to one tick (20 ms) after it arrives. Before this, a mode message right after a stop could clear it.
Clamps: `safety_config` parameter -> `config/safety.yaml`.
