# humanoid2/ros:jazzy image

`docker/ros/Dockerfile`: `ros:jazzy-ros-base` + `ros-jazzy-ros-gz` (Gazebo Harmonic) + `ros2_control`,
`gz_ros2_control`, `ros2_controllers` (incl. JTC), `xacro`, `robot_state_publisher`, `rviz2`, `urdfdom` tools,
colcon, Mesa, and from apt `python3-numpy` (1.26), `python3-yaml`, `python3-pytest`. Nothing comes from pip.
It's a separate image name from the Gurdy images (`gurdy2/*`, `gurdy3/*`), which are never touched.

## Size and build time (estimates, NOT measured: the image has not been built)
- Reference measured today with `docker images`: `gurdy2/ros:jazzy` = **5.87 GB** on disk. Its package set is
  a superset of ours (plus Nav2, slam_toolbox, MuJoCo, onnxruntime, langgraph).
- Expected `humanoid2/ros:jazzy`: **~4.5–5.5 GB** on disk. Gazebo + rviz2 + Mesa are most of it; Nav2 and
  MuJoCo are absent. Only the `ros:jazzy-ros-base` layers (~0.8 GB) are shared with the Gurdy images; the
  apt layers are separate, so budget the full size on disk.
- Build: dominated by apt downloads (~1–1.5 GB compressed). Expect **~10–25 min** on a home connection and
  < 2 min for re-builds that only touch the last layers. CPU-only build; no GPU.
- `colcon build` of this workspace inside the container: small pure-Python packages + one rosidl package
  (`humanoid_interfaces`). Expect ~1–2 min on first build.

## Rules
- One heavy job at a time: check `docker ps` and `docs/gpu_lock.md` before `docker compose up/run sim`.
- `ROS_DOMAIN_ID=43` and `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` keep it from talking to other projects' sims.
- Flags: `HUMANOID_FLAGS` points to `config/features.yaml` (all off). The day-1 script writes its own all-on
  copy under `docs/results/data/day1/` and passes `flags_file:=`; the committed file stays all off.
