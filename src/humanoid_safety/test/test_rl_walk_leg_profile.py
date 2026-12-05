"""rl_walk_policy leg profile (humanoid2, user decision 2026-12-05, INC-0072 / INC-0074): separate from the kinematic
`legs` caps (unchanged), values = the G1+ URDF actuator limits (copied, not tuned), used ONLY by the rl_walk_policy path."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from humanoid_common.joints import LEG_JOINTS
from humanoid_safety.config import load_safety_config

ROOT = Path(__file__).resolve().parents[3]
RAW = yaml.safe_load((ROOT / "src/humanoid_safety/config/safety.yaml").read_text())
URDF = ROOT / "src/humanoid_description/urdf/upstream/g1_pl.urdf"


def _urdf_limits():
    out = {}
    for j in ET.parse(URDF).getroot().iter("joint"):
        if j.get("name") in LEG_JOINTS:
            lim = j.find("limit")
            out[j.get("name")] = (float(lim.get("velocity")), float(lim.get("effort")))
    return out


def test_kinematic_leg_caps_unchanged():
    assert RAW["legs"]["velocity_caps_rad_s"] == {"hip": 5.0, "knee": 6.0, "ankle": 6.0}
    assert RAW["legs"]["stale_timeout_s"] == 0.3


def test_profile_equals_urdf_actuator_limits():
    cfg = load_safety_config()
    urdf = _urdf_limits()
    assert set(cfg.rl_walk_leg_caps) == set(LEG_JOINTS) == set(cfg.rl_walk_leg_effort)
    for n in LEG_JOINTS:
        assert cfg.rl_walk_leg_caps[n] == urdf[n][0], n
        assert cfg.rl_walk_leg_effort[n] == urdf[n][1], n


def test_profile_gate_uses_profile_caps_and_tight_positions():
    from humanoid_common.kinematics import URDFModel
    from humanoid_common.paths import G1PL_URDF
    from humanoid_safety.leg_gate import LegGate, leg_limits, rl_walk_leg_gate
    cfg = load_safety_config()
    g = rl_walk_leg_gate(cfg, URDFModel(G1PL_URDF), rate_hz=50.0)
    for n in LEG_JOINTS:
        assert abs(g.step_max[n] - cfg.rl_walk_leg_caps[n] / 50.0) < 1e-12
    assert g.limits == leg_limits(cfg, URDFModel(G1PL_URDF))          # positions: the tightened `legs` limits
    k = LegGate(cfg, leg_limits(cfg, URDFModel(G1PL_URDF)), rate_hz=50.0)  # the kinematic gate is untouched
    assert abs(k.step_max["left_knee_joint"] - 6.0 / 50.0) < 1e-12


def test_profile_used_only_by_rl_walk_policy_path():
    allowed = {"src/humanoid_safety/humanoid_safety/config.py", "src/humanoid_safety/humanoid_safety/leg_gate.py",
               "src/humanoid_rl/humanoid_rl/unitree/s0_eval.py", "src/humanoid_rl/humanoid_rl/walk_policy/gate_eval.py",
               "src/humanoid_safety/humanoid_safety/walk_policy_gate.py",
               "src/humanoid_rl/humanoid_rl/train/g1plus_walk_env.py"}   # S2: the walk policy trains against these caps
    for p in ROOT.glob("src/*/*/**/*.py"):
        rel = str(p.relative_to(ROOT))
        if "/test/" in rel:
            continue
        if re.search(r"rl_walk_leg_(caps|effort|gate)", p.read_text()):
            assert rel in allowed, f"{rel} uses the rl_walk_policy leg profile"


def test_mjcf_force_range_equals_profile_effort():
    cfg = load_safety_config()
    x = (ROOT / "src/humanoid_description/mjcf/g1_plus.xml").read_text()
    for n in LEG_JOINTS:
        m = re.search(rf'<joint name="{n}"[^>]*actuatorfrcrange="(-?[\d.]+) ([\d.]+)"', x)
        assert m and float(m.group(2)) == cfg.rl_walk_leg_effort[n], n
