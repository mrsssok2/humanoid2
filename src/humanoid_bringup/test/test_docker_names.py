"""humanoid2 must never address Docker objects of ~/projects/humanoid (CLAUDE.md rules 1 and 10).

Image, compose project, container names, GPU-lock holder names and the ROS domain all carry 'humanoid2', so a
`docker rm -f humanoid2_*` or a compose command here cannot hit the old project's containers or graph.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = sorted((ROOT / "scripts").glob("*.sh"))


def test_compose_project_image_and_domain():
    c = (ROOT / "compose.yaml").read_text()
    assert re.search(r"^name: humanoid2$", c, re.M)
    assert "image: humanoid2/ros:jazzy" in c
    assert not re.search(r"humanoid/ros", c)
    assert "ROS_DOMAIN_ID: ${ROS_DOMAIN_ID:-44}" in c      # humanoid uses 43, Gurdy 42


def test_container_names_are_humanoid2():
    for s in SCRIPTS:
        if s.name == "gpu_lock.sh":
            continue
        for m in re.finditer(r"^\s*(?:[A-Z_]+=\S*;\s*)*NAME=(\S+?)(?:;|\s|$)", s.read_text(), re.M):
            if m.group(1).startswith("$"):          # a function argument (e.g. a run name), not a container
                continue
            assert m.group(1).startswith("humanoid2_"), f"{s.name}: container NAME={m.group(1)}"


def test_lock_holder_names_are_humanoid2():
    for s in SCRIPTS:
        if s.name == "gpu_lock.sh":
            continue
        t = s.read_text()
        assert not re.search(r"[\"=]humanoid:", t), f"{s.name}: GPU-lock holder still 'humanoid:'"


def test_no_old_image_name_anywhere_in_scripts():
    for p in SCRIPTS + [ROOT / "docker/ros/Dockerfile"]:
        assert "humanoid/ros:jazzy" not in p.read_text(), p.name
