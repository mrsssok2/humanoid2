"""PRE-REGISTERED (2026-12-06, INC-0080; committed BEFORE the gate code and S2 run 3): the run-3 regression gate
(docs/walk_policy_thresholds.yaml s2_run3_gate), checked at every checkpoint >= 5M steps."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
TH = yaml.safe_load((ROOT / "docs/walk_policy_thresholds.yaml").read_text())["s2_run3_gate"]


def test_thresholds_are_the_pre_registered_ones():
    assert TH["from_steps"] == 5_000_000 and TH["episodes"] == 32 and TH["episode_s"] == 20.0
    assert TH["command"] == [0.3, 0.0, 0.0]
    assert TH["max_fall_rate"] == 0.10
    assert TH["speed_from_steps"] == 25_000_000 and TH["min_forward_speed_mps"] == 0.20


def test_decision_and_schedule():
    from humanoid_rl.train.s2_gate import decide_run3, due_run3, load_thresholds
    th = load_thresholds("s2_run3_gate")
    assert th == TH
    ok, falls3, falls4 = [False] * 32, [True] * 3 + [False] * 29, [True] * 4 + [False] * 28
    assert not due_run3(4_999_999, th) and due_run3(5_406_720, th) and due_run3(43_000_000, th)
    assert decide_run3([0.1] * 32, falls3, th, 10_000_000)["stop"] is False      # 3/32 = 0.094; speed not checked yet
    assert decide_run3([0.3] * 32, falls4, th, 10_000_000)["stop"] is True       # 4/32 = 0.125 > 0.10
    assert decide_run3([0.19] * 32, ok, th, 24_999_999)["stop"] is False
    assert decide_run3([0.19] * 32, ok, th, 25_000_000)["stop"] is True         # too slow from 25M
    assert decide_run3([0.20] * 32, ok, th, 30_000_000)["stop"] is False        # boundary: not < 0.20
    r = decide_run3([0.3] * 16 + [-0.3] * 16, ok, th, 30_000_000)              # backwards does not count
    assert r["stop"] is True
