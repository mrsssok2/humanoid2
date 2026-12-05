"""Static checks of the ROS layer that need no ROS (written before the files they check).

* launch files compile and declare the documented arguments; every xacro arg they pass exists in the xacro
* every *_node.py compiles and imports rclpy only inside itself (cores stay ROS-free)
* Dockerfile: based on ros:jazzy, installs the required apt packages, does not reuse gurdy image names
* compose.yaml parses; service names; humanoid image name; UDP 9871 published
* day-1 check script: bash -n clean, every listed step has a function, uses PASS/FAIL lines, thresholds file exists
"""
import py_compile
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
LAUNCH = ROOT / "src/humanoid_bringup/launch/sim.launch.py"
XACRO = ROOT / "src/humanoid_description/urdf/g1_plus.urdf.xacro"


def test_launch_compiles_and_declares_args():
    py_compile.compile(str(LAUNCH), doraise=True)
    src = LAUNCH.read_text()
    for arg in ("gui", "mock", "fixed_base", "rviz", "teleop", "brain", "bridge", "flags_file"):
        assert f'DeclareLaunchArgument("{arg}"' in src, arg
    xacro_args = set(re.findall(r'<xacro:arg name="(\w+)"', XACRO.read_text()))
    passed = set(re.findall(r'" (\w+):="', src))
    assert passed and passed <= xacro_args, passed - xacro_args


def test_nodes_compile_and_cores_are_ros_free():
    nodes = list(ROOT.glob("src/*/*/*_node.py"))
    names = {p.name for p in nodes}
    assert {"teleop_node.py", "brain_node.py", "mode_manager_node.py", "safety_node.py", "landmark_bridge_node.py"} <= names
    for p in nodes:
        py_compile.compile(str(p), doraise=True)
    for p in ROOT.glob("src/humanoid_*/humanoid_*/**/*.py"):
        if p.name.endswith("_node.py"):
            continue
        assert "import rclpy" not in p.read_text(), f"{p} imports rclpy outside a *_node.py"


def test_entry_points_match_nodes():
    for pkg, exe in [("humanoid_teleop", "teleop_node"), ("humanoid_brain", "brain_node"),
                     ("humanoid_control", "mode_manager_node"), ("humanoid_safety", "safety_node")]:
        setup = (ROOT / f"src/{pkg}/setup.py").read_text()
        assert f"{exe} = {pkg}.{exe}:main" in setup, (pkg, exe)


def test_dockerfile():
    d = (ROOT / "docker/ros/Dockerfile").read_text()
    assert re.search(r"^FROM ros:jazzy", d, re.M)
    for pkg in ("ros-jazzy-ros-gz", "ros-jazzy-gz-ros2-control", "ros-jazzy-ros2-control", "ros-jazzy-ros2-controllers",
                "ros-jazzy-xacro", "ros-jazzy-robot-state-publisher", "python3-numpy", "python3-yaml", "python3-pytest"):
        assert pkg in d, pkg
    assert "gurdy" not in d.lower()


def test_compose():
    c = yaml.safe_load((ROOT / "compose.yaml").read_text())
    assert c["name"] == "humanoid2"
    for svc in ("sim", "mock"):
        assert svc in c["services"], svc
        assert c["services"][svc]["image"].startswith("humanoid2/")
    assert any("9871" in str(p) and "udp" in str(p) for p in c["services"]["sim"].get("ports", []))


def test_day1_script_structure():
    s = ROOT / "scripts/day1_gazebo_checks.sh"
    r = subprocess.run(["bash", "-n", str(s)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    txt = s.read_text()
    steps = re.search(r"STEPS=\(([^)]*)\)", txt).group(1).split()
    assert len(steps) >= 6
    for st in steps:
        assert re.search(rf"^step_{st}\(\)", txt, re.M), st
    assert "PASS" in txt and "FAIL" in txt
    th = yaml.safe_load((ROOT / "docs/day1_thresholds.yaml").read_text())
    assert {"clip_tracking_rms_deg", "stream_latency_p95_ms"} <= set(th)
