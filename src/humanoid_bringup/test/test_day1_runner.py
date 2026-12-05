"""Held-out (committed before the fix): scripts/day1_gazebo_checks.sh fails loudly and stops promptly.

Day-1 run, 2026-11-27: 01_build failed inside the container in 0.5 s, but the script hung at ">>> 01_build"
(no container running), never printed FAIL and ignored Ctrl+C. Spec:
  * a failed step prints 'FAIL <step> ...' (also to summary.txt) and the script exits non-zero; never hangs;
  * `docker compose` never gets the terminal's stdin (compose.yaml has stdin_open: true);
  * single steps (`... 01_build`) exit non-zero when a step fails;
  * `... from STEP` = preflight (gate), take the GPU lock, then STEP .. the last step (gates stop the run);
  * SIGINT to the foreground process group (= Ctrl+C) or SIGTERM to the script: the running step is killed
    (even if it ignores INT/TERM), `docker rm -f humanoid2_day1` runs, the GPU lock line is removed, and the
    script exits (130 / 143) within 5 s.
No Docker here: the script runs on a copy of the repo skeleton with fake `docker`, `nvidia-smi` and `free`
first on PATH. A fake step can fail, read stdin until EOF, or hang ignoring INT/TERM.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts/day1_gazebo_checks.sh"
NAME = "humanoid2_day1"
LOCK_FREE = "| _(none)_ | | | |"

FAKE_DOCKER = r"""#!/usr/bin/env bash
echo "$*" >> "$FAKE_LOG"
case "$1" in
  info|rm|ps) exit 0 ;;                                   # daemon up, nothing running (ps prints nothing)
  images) echo 4.98GB; exit 0 ;;
  compose)
    case "$2" in
      build) exit 0 ;;
      run)
        echo $$ >> "$FAKE_PIDS"
        case "$FAKE_MODE" in
          fail)  echo "[0.518s] ERROR:colcon:colcon build: Unable to order packages topologically:"; exit 1 ;;
          stdin) cat > /dev/null; echo "stdin reached EOF"; exit 1 ;;
          hang)  trap '' INT TERM; sleep 300 & echo $! >> "$FAKE_PIDS"; wait; wait ;;
          big)   seq 1 200000; echo END-OF-BIG-OUTPUT; exit 0 ;;
          exec)  while [ "$1" != -c ]; do shift; done                          # run the step's real command,
                 exec env -i HOME="$HOME" PATH="$PATH" bash -c "$2" ;;       # host env not inherited (container)
                                                                             # against the fake ROS tools
        esac ;;
    esac ;;
esac
exit 0
"""


def _exe(path: Path, text: str):
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def tree(tmp_path):
    """A repo skeleton the script can run in, plus fake tools; returns (root, env)."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(SCRIPT, root / "scripts" / SCRIPT.name)
    (root / "docs").mkdir()
    shutil.copy2(REPO / "docs/day1_thresholds.yaml", root / "docs/day1_thresholds.yaml")
    (root / "docs/gpu_lock.md").write_text("# GPU lock\n\n| started (IST) | job | owner / project | expected end |\n"
                                           f"|---|---|---|---|\n{LOCK_FREE}\n")
    meshes = root / "src/humanoid_description/meshes"
    meshes.mkdir(parents=True)
    (meshes / "pelvis.STL").write_text("solid x\nendsolid x\n")
    for f in REPO.glob("src/*/package.xml"):
        (root / "src" / f.parent.name).mkdir(exist_ok=True)
        shutil.copy2(f, root / "src" / f.parent.name / "package.xml")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    _exe(bin_ / "docker", FAKE_DOCKER)
    _exe(bin_ / "nvidia-smi", "#!/usr/bin/env bash\nexit 0\n")      # no compute apps
    _exe(bin_ / "free", "#!/usr/bin/env bash\necho '              total        used        free      shared"
                        "  buff/cache   available'\necho 'Mem:           7942        2000        4000          79"
                        "        2000        6000'\n")
    env = dict(os.environ, PATH=f"{bin_}:{Path(sys.executable).parent}:{os.environ['PATH']}",
               FAKE_LOG=str(tmp_path / "docker.log"), FAKE_PIDS=str(tmp_path / "pids"))
    env.pop("DAY1_IGNORE_GPU_APPS", None)
    (tmp_path / "docker.log").touch()
    yield root, env
    for line in (tmp_path / "pids").read_text().split() if (tmp_path / "pids").exists() else []:
        try:
            os.kill(int(line), signal.SIGKILL)
        except ProcessLookupError:
            pass


def start(root, env, mode, *args, stdin=subprocess.DEVNULL):
    env = dict(env, FAKE_MODE=mode)
    return subprocess.Popen([str(root / "scripts" / SCRIPT.name), *args], env=env, stdin=stdin,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)


def finish(p, limit):
    """Wait WITHOUT closing the script's stdin (communicate() would close it and hide a stdin hang)."""
    try:
        p.wait(timeout=limit)
        return p.stdout.read()
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        pytest.fail(f"script still running after {limit} s (hang). Output so far:\n{p.stdout.read()}")
    finally:
        if p.stdin:
            p.stdin.close()


def summary(root):
    return (root / "docs/results/data/day1/summary.txt").read_text()


def lock_line(root):
    return [ln for ln in (root / "docs/gpu_lock.md").read_text().splitlines() if ln.startswith("| ")][-1]


# ---------------------------------------------------------------- a failing step fails loudly
def test_failed_single_step_prints_fail_and_exits_nonzero(tree):
    root, env = tree
    p = start(root, env, "fail", "01_build")
    out = finish(p, 20)
    assert p.returncode != 0, out
    assert "FAIL 01_build" in out and "FAIL 01_build" in summary(root)
    assert "Unable to order packages" in (root / "docs/results/data/day1/01_build/console.log").read_text()


def test_from_01_build_stops_at_failed_gate(tree):
    root, env = tree
    p = start(root, env, "fail", "from", "01_build")
    out = finish(p, 30)
    assert p.returncode != 0, out
    assert "PASS 00_preflight" in out and "FAIL 01_build" in out
    assert "00_image" not in summary(root).split("PASS 00_preflight")[-1]      # started from 01_build
    assert "02_unit_in_image" not in summary(root)                              # gate stopped the run
    assert lock_line(root) == LOCK_FREE                                         # lock released


def test_compose_never_reads_the_terminal(tree):
    """An open stdin that never reaches EOF (like a terminal) must not block a step."""
    root, env = tree
    p = start(root, env, "stdin", "01_build", stdin=subprocess.PIPE)           # pipe stays open
    out = finish(p, 20)
    assert p.returncode != 0 and "FAIL 01_build" in out, out


def test_unknown_step_is_an_error(tree):
    root, env = tree
    p = start(root, env, "fail", "01_bild")
    out = finish(p, 10)
    assert p.returncode != 0 and "01_bild" in out


# ---------------------------------------------------------------- Ctrl+C / SIGTERM stop everything fast
@pytest.mark.parametrize("sig, code, to_group", [(signal.SIGINT, 130, True), (signal.SIGTERM, 143, False)])
def test_signal_stops_hung_step_within_5s(tree, sig, code, to_group):
    root, env = tree
    log = Path(env["FAKE_LOG"])
    p = start(root, env, "hang", "all", stdin=subprocess.PIPE)               # image passes, 01_build hangs
    t_end = time.monotonic() + 20
    pids = Path(env["FAKE_PIDS"])
    while not pids.exists() or len(pids.read_text().split()) < 2:            # stub bash + its sleep
        assert p.poll() is None and time.monotonic() < t_end, "fake step never started"
        time.sleep(0.05)
    time.sleep(0.5)
    assert "day1 lock" in lock_line(root), "GPU lock not taken while running"
    n_rm = log.read_text().count(f"rm -f {NAME}")
    t0 = time.monotonic()
    if to_group:
        os.killpg(p.pid, sig)                                                   # what Ctrl+C does
    else:
        p.send_signal(sig)
    finish(p, 5)
    dt = time.monotonic() - t0
    assert dt <= 5.0, dt
    assert p.returncode == code, p.returncode
    assert log.read_text().count(f"rm -f {NAME}") > n_rm, "container not removed"
    assert lock_line(root) == LOCK_FREE
    time.sleep(0.5)
    alive = []
    for pid in map(int, Path(env["FAKE_PIDS"]).read_text().split()):
        try:
            os.kill(pid, 0)
            st = Path(f"/proc/{pid}/stat").read_text().split(") ")[-1][0]
            if st != "Z":
                alive.append(pid)
        except (ProcessLookupError, FileNotFoundError):
            pass
    assert not alive, f"step processes survived: {alive}"


# ---------------------------------------------------------------- 01_build checks every workspace package
def test_build_step_checks_every_package():
    src = SCRIPT.read_text()
    assert "src/*/package.xml" in src or all(f.parent.name in src for f in REPO.glob("src/*/package.xml"))


# ---------------------------------------------------------------- output capture (day-1 re-run: BrokenPipeError)
FAKE_ROS = {
    "colcon": "mkdir -p install && : > install/setup.bash && echo 'Summary: 8 packages finished'",
    "xacro": "echo '<robot name=\"g1\"/>'",
    "check_urdf": "echo 'robot name is: g1'; echo '---------- Successfully Parsed XML ---------------'",
    # ros2 interface show prints far more than a pipe buffer, like the real one with nested messages
    "ros2": 'case "$1 $2" in "pkg prefix") echo /opt/fake;; "interface show") seq 1 100000;; esac',
}


def test_step_with_lots_of_output_is_captured_whole(tree):
    root, env = tree
    p = start(root, env, "big", "01_build")
    out = finish(p, 30)
    assert p.returncode == 0 and "PASS 01_build" in out, out
    log = (root / "docs/results/data/day1/01_build/console.log").read_text().splitlines()
    assert log[-1] == "END-OF-BIG-OUTPUT" and "200000" in log


def test_build_step_command_survives_long_tool_output(tree, tmp_path):
    """The real 01_build command, run by fake docker against fake colcon / ros2 / xacro / check_urdf."""
    root, env = tree
    for name, body in FAKE_ROS.items():
        _exe(tmp_path / "bin" / name, f"#!/usr/bin/env bash\n{body}\n")
    home = tmp_path / "home"
    home.mkdir()
    (home / "humanoid").symlink_to(root)
    p = start(root, dict(env, HOME=str(home)), "exec", "01_build")
    out = finish(p, 30)
    log = (root / "docs/results/data/day1/01_build/console.log").read_text()
    assert "BrokenPipe" not in log and "Broken pipe" not in log, log[-2000:]
    assert p.returncode == 0 and "PASS 01_build" in out, (out, log[-2000:])


def test_no_early_exit_readers_under_pipefail():
    """`cmd | head` / `cmd | grep -q` under pipefail: the reader exits early, cmd dies of EPIPE, the pipeline
    fails (day 1: `ros2 interface show ... | head -3` failed 01_build after a good build)."""
    import re
    bad = [ln for ln in SCRIPT.read_text().splitlines() if re.search(r"\|\s*(head|grep -q|grep -m|sed [^|]*q)\b", ln)]
    assert not bad, bad


# ---------------------------------------------------------------- per-step launch arguments reach the container
def test_launch_args_reach_the_container(tree, tmp_path):
    """Day 1: LAUNCH_ARGS was set on the host but expanded inside the container (empty there), so 03_mock_hw ran
    Gazebo instead of mock hardware and 07 / 09 kept brain + teleop on."""
    root, env = tree
    rec = tmp_path / "ros2_args"
    _exe(tmp_path / "bin" / "ros2", f'#!/usr/bin/env bash\n[ "$1" = launch ] && echo "$*" >> {rec}\nexit 0\n')
    home = tmp_path / "home"
    home.mkdir()
    (home / "humanoid").symlink_to(root)
    p = start(root, dict(env, HOME=str(home)), "exec", "03_mock_hw", "07_safety_gate")
    finish(p, 60)                                  # the probes themselves fail here (no rclpy / probe script)
    launches = rec.read_text().splitlines()
    assert len(launches) == 2, launches
    assert "mock:=true" in launches[0]
    assert "brain:=false" in launches[1] and "teleop:=false" in launches[1]
