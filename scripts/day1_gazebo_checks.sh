#!/usr/bin/env bash
# Humanoid day-1 Gazebo / ROS checks, in order. Written 2026-11-27; 00_preflight + 00_image have run for real.
#
#   scripts/day1_gazebo_checks.sh list             # show the steps
#   scripts/day1_gazebo_checks.sh all              # every step in order (stops at the first FAIL of a [gate] step)
#                                                  # = 00_preflight, 00_image, 01..09; see docs/day1_runbook.md
#   scripts/day1_gazebo_checks.sh from 01_build    # preflight, then 01_build .. 09 (same gates, lock, summary)
#   scripts/day1_gazebo_checks.sh 04_spawn         # one step (several may be given); exit 1 if any FAILs
#   scripts/day1_gazebo_checks.sh stop             # remove the check container
#
# Every step: headless (gui:=false), ONE container at a time (name humanoid_day1), a hard timeout, its own log
# directory docs/results/data/day1/<step>/ (console.log, launch.log, probe JSON) and exactly one line
# 'PASS <step> ...' / 'FAIL <step> ...' / 'SKIP <step> ...' appended to docs/results/data/day1/summary.txt.
# Thresholds are pre-registered in docs/day1_thresholds.yaml. Nothing else may run in Docker (checked: the GPU
# and RAM are shared with other projects, CLAUDE.md rule 4).
#
# Ctrl+C / SIGTERM: the running step is killed (its whole process group, KILL after 1 s), the container is removed,
# the GPU lock line is released and the script exits 130 / 143 within ~4 s. A step's docker command never gets the
# terminal's stdin (compose.yaml has stdin_open: true; on day 1 that left `compose run` hanging after a failed build).
# Step output goes straight to its console.log (no reader in between). Inside steps (pipefail): never pipe into a
# reader that exits early (head, grep -q); the writer dies of EPIPE and fails the step. Write to a file
# and read that, or use `sed -n 1,Np` which reads to the end.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=docs/results/data/day1
SUMMARY=$OUT/summary.txt
NAME=humanoid2_day1
mkdir -p "$OUT"

STEPS=(00_preflight 00_image 01_build 02_unit_in_image 03_mock_hw 04_spawn 05_builtin_clips 06_pose_stream 07_safety_gate 08_stop 09_rtf)
GATES=" 00_preflight 00_image 01_build 03_mock_hw 04_spawn "        # a FAIL here stops `all`

# day-1 flags: the committed config/features.yaml stays all-off; this local copy turns on what the checks need
FLAGS=$OUT/flags_day1.yaml
cat > "$FLAGS" <<'YAML'
camera_mode: true
camera_mirror: false
camera_use_hands: false
camera_use_torso: false
camera_use_head: false
camera_unflip_mirrored_frames: false
command_mode: true
teach_mode: true
voice_editing: true
vision_commands: false
dance_mode: false
rl_balance_policy: false
prosthetic_hand_link: false
YAML

CHILD=""     # pid of the step command running now; `timeout` makes it the leader of its own process group
LOCKED=0

cleanup() { timeout 3 docker rm -f "$NAME" >/dev/null 2>&1 || true; }

# bg_run LOG TIMEOUT_S CMD...: CMD under a hard timeout, stdin from /dev/null, output appended to LOG.
# It runs in the background and we `wait` for it: bash runs a trap only after a FOREGROUND child exits, which is
# why Ctrl+C used to do nothing; `wait` returns as soon as a trapped signal arrives.
bg_run() {
  local log=$1 tmo=$2; shift 2
  timeout --signal=INT --kill-after=15 "$tmo" "$@" < /dev/null >> "$log" 2>&1 &
  CHILD=$!
  wait "$CHILD"; local rc=$?
  CHILD=""
  return $rc
}

on_signal() {   # on_signal EXIT_CODE
  trap '' INT TERM
  echo "interrupted: stopping the running step, removing $NAME" >&2
  if [ -n "$CHILD" ]; then
    kill -TERM -- "-$CHILD" "$CHILD" 2>/dev/null
    for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$CHILD" 2>/dev/null || break; sleep 0.1; done
    kill -KILL -- "-$CHILD" "$CHILD" 2>/dev/null
  fi
  cleanup
  exit "$1"      # the EXIT trap releases the GPU lock
}
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap '[ "$LOCKED" = 1 ] && gpu_lock off' EXIT

result() {   # result STEP STATUS MESSAGE
  echo "$2 $1 $(date '+%F %T') $3" | tee -a "$SUMMARY"
}

# run_in STEP TIMEOUT_S SERVICE 'bash commands inside the container (repo at ~/humanoid, workspace sourced)'
run_in() {
  local step=$1 tmo=$2 svc=$3 cmd=$4 dir=$OUT/$1
  rm -rf "$dir"; mkdir -p "$dir"
  if [ -n "$(timeout 5 docker ps -q)" ]; then
    echo "other containers are running:"; timeout 5 docker ps --format '  {{.Names}}'
    result "$step" FAIL "not started: docker ps not empty (one heavy job at a time)"; return 1
  fi
  : > "$dir/console.log"
  bg_run "$dir/console.log" "$tmo" docker compose run --rm -T --name "$NAME" "$svc" bash -c "
    set -o pipefail; cd ~/humanoid; set +u; source install/setup.bash 2>/dev/null || true
    export HUMANOID_FLAGS=\$HOME/humanoid/$FLAGS STEP_DIR=\$HOME/humanoid/$dir LAUNCH_ARGS='${LAUNCH_ARGS:-}'
    $cmd"
  local rc=$?
  cleanup
  [ $rc -eq 124 ] && echo "TIMEOUT after ${tmo}s" >> "$dir/console.log"
  return $rc
}

# start the stack in the background inside the container and wait until /joint_states flows
SIM_UP='(ros2 launch humanoid_bringup sim.launch.py gui:=false flags_file:=$HUMANOID_FLAGS $LAUNCH_ARGS > $STEP_DIR/launch.log 2>&1 &)
  for i in $(seq 1 90); do timeout 3 ros2 topic echo --once /joint_states >/dev/null 2>&1 && break; sleep 2; done
  sleep 5
  ros2 control list_controllers 2>&1 | tee $STEP_DIR/controllers.txt'

probe_result() {   # probe_result STEP  -> turns the probe's PASS/FAIL line into the summary line
  local l; l=$(grep -E "^(PASS|FAIL) " "$OUT/$1/console.log" | tail -1)
  case $l in PASS*) result "$1" PASS "${l#PASS }";; FAIL*) result "$1" FAIL "${l#FAIL }"; return 1;;
             *) result "$1" FAIL "no probe result (see console.log / launch.log)"; return 1;; esac
}

th() { python3 -c "import yaml,sys; print(yaml.safe_load(open('docs/day1_thresholds.yaml'))[sys.argv[1]])" "$1"; }

step_00_preflight() {  # [gate] host only, nothing started: Docker free, GPU free, RAM, meshes, GPU lock
  local dir=$OUT/00_preflight why="" ram gpu min_ram; rm -rf "$dir"; mkdir -p "$dir"
  {
    timeout 10 docker info >/dev/null 2>&1 || why+="docker daemon not reachable; "
    [ -z "$(timeout 5 docker ps -q 2>/dev/null)" ] || why+="containers running: $(timeout 5 docker ps --format '{{.Names}}' | tr '\n' ' '); "
    if command -v nvidia-smi >/dev/null; then
      gpu=$(timeout 10 nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1)
      echo "gpu compute apps: ${gpu:-none}"
      [ -z "$gpu" ] || [ "${DAY1_IGNORE_GPU_APPS:-0}" = 1 ] || why+="GPU busy: ${gpu//$'\n'/; }; "
    else echo "nvidia-smi missing: Gazebo will fall back to CPU rendering (GZ_GALLIUM_DRIVER=llvmpipe)"; fi
    ram=$(free -m | awk '/^Mem:/ {print $7}'); min_ram=$(th preflight_min_available_mb)
    echo "available RAM ${ram} MB (need >= ${min_ram})"
    [ "$ram" -ge "$min_ram" ] || why+="only ${ram} MB RAM available (< ${min_ram}); "
    ls src/humanoid_description/meshes/*.STL >/dev/null 2>&1 || why+="meshes missing: run scripts/fetch_meshes.sh; "
    grep -qE '^\| [0-9]' docs/gpu_lock.md && why+="docs/gpu_lock.md has a running entry; "
    true
  } > "$dir/console.log" 2>&1
  if [ -z "$why" ]; then result 00_preflight PASS "docker idle, GPU free, ${ram} MB RAM available, meshes present"
  else result 00_preflight FAIL "${why% }"; return 1; fi
}

step_00_image() {      # [gate] build (or reuse cached layers of) humanoid2/ros:jazzy; ~10-25 min the first time
  local dir=$OUT/00_image t0=$SECONDS; rm -rf "$dir"; mkdir -p "$dir"
  : > "$dir/console.log"
  if bg_run "$dir/console.log" 3600 docker compose build sim; then
    result 00_image PASS "humanoid2/ros:jazzy $(timeout 10 docker images humanoid2/ros:jazzy --format '{{.Size}}') in $((SECONDS - t0)) s"
  else result 00_image FAIL "docker compose build failed or timed out (see $dir/console.log)"; return 1; fi
}

gpu_lock() {   # gpu_lock on|off: the CLAUDE.md rule-4 lock line in docs/gpu_lock.md while `all` runs
  local tag="<!-- day1 lock -->"
  if [ "$1" = on ]; then
    sed -i "s#^| _(none)_ | | | |\$#| $(TZ=Asia/Kolkata date '+%F %H:%M') | Gazebo day-1 checks (headless) | humanoid | ~2 h later | $tag#" docs/gpu_lock.md
  else
    sed -i "s#^| .* $tag\$#| _(none)_ | | | |#" docs/gpu_lock.md
  fi
}

PKGS=$(for f in src/*/package.xml; do basename "$(dirname "$f")"; done | tr '\n' ' ')   # every workspace package

step_01_build() {      # [gate] workspace builds; xacro expands (fixed + floating, gz + mock); check_urdf is happy
  run_in 01_build 1800 sim "PKGS='$PKGS'"'
    colcon build --symlink-install --event-handlers console_cohesion+ 2>&1 | tail -30 && source install/setup.bash &&
    X=$(ros2 pkg prefix humanoid_description)/share/humanoid_description/urdf/g1_plus.urdf.xacro &&
    xacro $X > $STEP_DIR/fixed.urdf && xacro $X fixed_base:=false > $STEP_DIR/floating.urdf &&
    xacro $X sim:=mock > $STEP_DIR/mock.urdf && check_urdf $STEP_DIR/fixed.urdf | tail -3 &&
    check_urdf $STEP_DIR/floating.urdf | tail -3 &&
    for p in $PKGS; do
      ros2 pkg prefix $p >/dev/null || { echo "MISSING $p"; exit 1; }; done &&
    ros2 interface show humanoid_interfaces/msg/HumanPose > $STEP_DIR/HumanPose.txt && sed -n 1,3p $STEP_DIR/HumanPose.txt'
  if [ $? -eq 0 ]; then result 01_build PASS "built $(wc -w <<<"$PKGS") packages, URDFs valid (fixed/floating/mock), HumanPose generated"
  else result 01_build FAIL "see $OUT/01_build/console.log"; return 1; fi
}

step_02_unit_in_image() {   # the whole host suite again inside the image (Python 3.12, numpy 1.26 instead of 3.14 / 2.x)
  run_in 02_unit_in_image 900 sim 'python3 -m pytest 2>&1 | tail -15'   # pytest.ini adds -q; -qq hides the summary
  local s; s=$(grep -E "[0-9]+ (passed|failed)" "$OUT/02_unit_in_image/console.log" | tail -1)
  if grep -qE "[0-9]+ failed|[0-9]+ errors?" "$OUT/02_unit_in_image/console.log" || [ -z "$s" ]; then
    result 02_unit_in_image FAIL "${s:-no pytest summary} $(grep ^FAILED "$OUT/02_unit_in_image/console.log" | sed -n 1,5p | tr '\n' ' ')"; return 1
  else result 02_unit_in_image PASS "$s"; fi
}

step_03_mock_hw() {    # [gate] mock hardware (no Gazebo): controllers active, brain -> safety -> JTC loop runs every clip
  LAUNCH_ARGS="mock:=true" run_in 03_mock_hw 600 mock "$SIM_UP
    grep -q 'upper_body_trajectory_controller.*active' \$STEP_DIR/controllers.txt || { echo 'FAIL mock: trajectory controller not active'; exit 1; }
    grep -q 'joint_state_broadcaster.*active' \$STEP_DIR/controllers.txt || { echo 'FAIL mock: joint_state_broadcaster not active'; exit 1; }
    python3 scripts/day1_probe.py clips \$STEP_DIR/clips.json"
  probe_result 03_mock_hw
}

step_04_spawn() {      # [gate] Gazebo: G1+ spawns welded at the pelvis, controllers active, holds still
  LAUNCH_ARGS="" run_in 04_spawn 600 sim "$SIM_UP
    grep -q 'upper_body_trajectory_controller.*active' \$STEP_DIR/controllers.txt || { echo 'FAIL trajectory controller not active'; exit 1; }
    grep -q 'upper_body_position_controller.*inactive' \$STEP_DIR/controllers.txt || echo 'note: position controller not loaded inactive'
    python3 scripts/day1_probe.py spawn \$STEP_DIR/spawn.json"
  probe_result 04_spawn
}

step_05_builtin_clips() {   # every built-in clip via /humanoid/text; tracking error per clip vs the commanded trajectory
  LAUNCH_ARGS="" run_in 05_builtin_clips 900 sim "$SIM_UP
    python3 scripts/day1_probe.py clips \$STEP_DIR/clips.json"
  probe_result 05_builtin_clips
}

step_06_pose_stream() {     # camera mode: synthetic HMN1 stream -> bridge -> teleop -> safety gate -> JTC; latency + tracking
  LAUNCH_ARGS="" run_in 06_pose_stream 600 sim "$SIM_UP
    python3 scripts/day1_probe.py stream \$STEP_DIR/stream.json"
  probe_result 06_pose_stream
}

step_07_safety_gate() {     # unsafe trajectories straight to /humanoid/cmd/brain are rejected, nothing reaches the controller
  LAUNCH_ARGS="brain:=false teleop:=false" run_in 07_safety_gate 300 sim "$SIM_UP
    python3 scripts/day1_probe.py safety \$STEP_DIR/safety.json"
  probe_result 07_safety_gate
}

step_08_stop() {            # /humanoid/stop mid-dance: cancelled event, joints settle fast
  LAUNCH_ARGS="" run_in 08_stop 300 sim "$SIM_UP
    python3 scripts/day1_probe.py stop \$STEP_DIR/stop.json"
  probe_result 08_stop
}

step_09_rtf() {             # Gazebo real-time factor with the model loaded (headless)
  LAUNCH_ARGS="brain:=false teleop:=false" run_in 09_rtf 300 sim "$SIM_UP
    timeout 20 gz topic -e -t /stats -n 20 > \$STEP_DIR/stats.txt 2>&1
    python3 - \$STEP_DIR/stats.txt <<'PY'
import re, sys, yaml
th = yaml.safe_load(open('docs/day1_thresholds.yaml'))['rtf_min']
v = [float(x) for x in re.findall(r'real_time_factor:\s*([0-9.]+)', open(sys.argv[1]).read())]
if not v: print('FAIL rtf no /stats messages'); sys.exit(1)
m = sum(v) / len(v)
print(('PASS' if m >= th else 'FAIL') + f' rtf mean {m:.2f} over {len(v)} msgs (>= {th})')
PY"
  probe_result 09_rtf
}

known() { [[ " ${STEPS[*]} " == *" $1 "* ]] || { echo "unknown step '$1' (scripts/day1_gazebo_checks.sh list)"; exit 2; }; }

run_from() {   # run_from FIRST: preflight (gate), GPU lock, then FIRST .. the last step
  local first=$1 mode=$2 sel=() on=0 s
  known "$first"
  for s in "${STEPS[@]:1}"; do [ "$s" = "$first" ] && on=1; [ $on = 1 ] && sel+=("$s"); done
  [ "$first" = 00_preflight ] && sel=("${STEPS[@]:1}")
  echo "=== day1 $mode $(date '+%F %T') ===" >> "$SUMMARY"
  step_00_preflight || { echo "preflight failed: nothing started (see $SUMMARY)"; exit 1; }
  gpu_lock on; LOCKED=1
  for s in "${sel[@]}"; do
    echo ">>> $s"
    if ! "step_$s" && [[ $GATES == *" $s "* ]]; then echo "gate $s failed: stopping"; break; fi
  done
  echo "=== summary (this run) ==="; RUN=$(sed -n "/^=== day1 /h; //!H; \${x;p}" "$SUMMARY"); echo "$RUN"
  local n_pass n_fail n=$(( ${#sel[@]} + 1 ))
  n_pass=$(grep -c '^PASS' <<<"$RUN"); n_fail=$(grep -c '^FAIL' <<<"$RUN")
  echo "=== $n_pass PASS, $n_fail FAIL, $(( n - n_pass - n_fail )) not run (of $n) ==="
  [ "$n_fail" -eq 0 ] && [ "$n_pass" -eq "$n" ]
}

case "${1:-list}" in
  list) printf '%s\n' "${STEPS[@]}" ;;
  stop) cleanup; echo "removed $NAME (if it was running)" ;;
  all)  run_from 00_image all ;;
  from) [ $# -eq 2 ] || { echo "usage: $0 from STEP"; exit 2; }; run_from "$2" "from $2" ;;
  *) for s in "$@"; do known "$s"; done
     rc=0; for s in "$@"; do "step_$s" || rc=1; done; exit $rc ;;
esac
