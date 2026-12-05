"""S3 (humanoid2): webcam walk intent -> safety node -> /humanoid/base/cmd_vel for the physics walking policy (flag
rl_walk_policy), and the policy's leg targets back through the safety node. Thresholds: docs/walk_policy_thresholds.yaml
cmd_path (pre-registered f40e95b). Written BEFORE walk_policy_gate.py."""
import re
from pathlib import Path

import pytest
import yaml

from humanoid_common.joints import LEG_JOINTS
from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF
from humanoid_safety.config import load_safety_config

ROOT = Path(__file__).resolve().parents[3]
TH = yaml.safe_load((ROOT / "docs/walk_policy_thresholds.yaml").read_text())["cmd_path"]
CFG = load_safety_config()
RATE = 50.0
STAND = {n: v for n, v in zip(LEG_JOINTS, [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2)}


@pytest.fixture
def gate():
    from humanoid_safety.walk_policy_gate import WalkPolicyGate
    return WalkPolicyGate(CFG, URDFModel(G1PL_URDF), RATE)


def tick(g, now, **kw):
    a = dict(stop=False, allowed=True, walk_req=None, walk_req_t=None, leg_target=None, leg_target_t=None,
             measured=STAND, fallen=False)
    a.update(kw)
    return g.tick(now, **a)


def test_stop_wins_same_tick(gate):
    assert TH["stop_wins_same_tick"] is True
    out = tick(gate, 1.0, stop=True, walk_req=(1.0, 0.0, 0.0), walk_req_t=1.0)
    assert out.cmd_vel == (0.0, 0.0, 0.0) and out.cmd_status == "stopped"


def test_stop_latched_until_cleared(gate):
    tick(gate, 1.0, stop=True)
    assert tick(gate, 1.02, walk_req=(1.0, 0.0, 0.0), walk_req_t=1.02).cmd_vel == (0.0, 0.0, 0.0)
    gate.clear_stop()
    assert tick(gate, 1.04, walk_req=(1.0, 0.0, 0.0), walk_req_t=1.04).cmd_vel[0] > 0


def test_stale_request_is_zero(gate):
    assert TH["stale_request_zero_s"] == CFG.walk_request_timeout_s
    assert tick(gate, 1.0, walk_req=(1.0, 0.0, 0.0), walk_req_t=1.0).cmd_vel[0] > 0
    out = tick(gate, 1.0 + CFG.walk_request_timeout_s + 0.01, walk_req=(1.0, 0.0, 0.0), walk_req_t=1.0)
    assert out.cmd_vel == (0.0, 0.0, 0.0) and out.cmd_status == "stale"


@pytest.mark.parametrize("u", [(5.0, -5.0, 3.0), (-1.0, 1.0, -1.0), (0.5, 0.5, 0.5)])
def test_caps_and_no_turning(gate, u):
    assert TH["cmd_within_caps"] is True
    vx, vy, wz = tick(gate, 1.0, walk_req=u, walk_req_t=1.0).cmd_vel
    mx, my, _ = CFG.walk_max_speed
    assert abs(vx) <= mx + 1e-12 and abs(vy) <= my + 1e-12 and wz == 0.0


def test_not_allowed_zeroes_walk_but_legs_keep_balancing(gate):
    tgt = dict(STAND, left_knee_joint=0.35)
    out = tick(gate, 1.0, allowed=False, walk_req=(1.0, 0, 0), walk_req_t=1.0, leg_target=tgt, leg_target_t=1.0)
    assert out.cmd_vel == (0.0, 0.0, 0.0)
    assert out.legs["left_knee_joint"] == pytest.approx(0.35)       # a balancing policy is never cut off


def test_legs_pass_while_stopped_through_urdf_profile(gate):
    tick(gate, 1.0, stop=True)
    far = dict(STAND, left_knee_joint=2.0)
    out = tick(gate, 1.02, leg_target=far, leg_target_t=1.02)
    step = CFG.rl_walk_leg_caps["left_knee_joint"] / RATE
    assert out.legs["left_knee_joint"] == pytest.approx(0.3 + step) and out.leg_status == "rate_limited"


def test_leg_positions_clamped_to_tight_limits(gate):
    out = tick(gate, 1.0, leg_target=dict(STAND, left_hip_yaw_joint=0.79), leg_target_t=1.0)
    out = tick(gate, 1.02, leg_target=dict(STAND, left_hip_yaw_joint=5.0), leg_target_t=1.02)
    assert out.legs["left_hip_yaw_joint"] <= CFG.leg_limits["left_hip_yaw_joint"][1] + 1e-12


def test_fall_freezes_measured_and_latches(gate):
    meas = dict(STAND, left_knee_joint=1.1)
    out = tick(gate, 1.0, fallen=True, measured=meas, walk_req=(1.0, 0, 0), walk_req_t=1.0,
               leg_target=STAND, leg_target_t=1.0)
    assert out.cmd_vel == (0.0, 0.0, 0.0) and out.legs["left_knee_joint"] == pytest.approx(1.1)
    out = tick(gate, 1.02, leg_target=STAND, leg_target_t=1.02)       # fallen stays latched
    assert out.legs["left_knee_joint"] == pytest.approx(1.1) and out.leg_status == "fallen"


def test_no_numbers_in_gate_code():
    src = (ROOT / "src/humanoid_safety/humanoid_safety/walk_policy_gate.py").read_text()
    code = "\n".join(l.split("#")[0] for l in src.splitlines() if not l.strip().startswith(('"', "'")))
    nums = re.findall(r"(?<![\w.])\d+\.\d+", code)
    assert all(float(x) == 0.0 for x in nums), f"clamp numbers belong in safety.yaml: {nums}"


def test_only_safety_node_publishes_cmd_vel_and_walk_actuator():
    assert TH["walk_policy_publishes_only_to_safety_input"] is True
    from humanoid_safety.walk_policy_gate import WALK_POLICY_ACTUATOR, WALK_POLICY_TARGET
    for p in ROOT.glob("src/*/*/**/*_node.py"):
        t = p.read_text()
        pubs = re.findall(r"create_publisher\(\s*\w+\s*,\s*([^,]+),", t)
        for topic in pubs:
            if "cmd_vel" in topic or "WALK_POLICY_ACTUATOR" in topic or WALK_POLICY_ACTUATOR in topic:
                assert p.name == "safety_node.py", f"{p.name} publishes {topic}"
            if "WALK_POLICY_TARGET" in topic or WALK_POLICY_TARGET in topic:
                assert p.name != "safety_node.py"
