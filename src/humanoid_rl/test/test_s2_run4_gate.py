"""PRE-REGISTERED (2026-12-06, INC-0081; committed BEFORE its code and S2 run 4): run-4 regression gate
(docs/walk_policy_thresholds.yaml s2_run4_gate), every checkpoint >= 5M, speed checked from 5M."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
TH = yaml.safe_load((ROOT / "docs/walk_policy_thresholds.yaml").read_text())["s2_run4_gate"]


def test_thresholds_are_the_pre_registered_ones():
    assert TH["from_steps"] == 5_000_000 and TH["speed_from_steps"] == 5_000_000
    assert TH["episodes"] == 32 and TH["episode_s"] == 20.0 and TH["command"] == [0.3, 0.0, 0.0]
    assert TH["max_fall_rate"] == 0.10 and TH["min_forward_speed_mps"] == 0.20


def test_decision_uses_the_run3_rule_with_these_numbers():
    from humanoid_rl.train.s2_gate import decide_run3, due_run3, load_thresholds
    th = load_thresholds("s2_run4_gate")
    assert th == TH
    ok = [False] * 32
    assert not due_run3(4_000_000, th) and due_run3(5_000_000, th)
    assert decide_run3([0.19] * 32, ok, th, 5_500_000)["stop"] is True         # speed checked from 5M
    assert decide_run3([0.25] * 32, [True] * 4 + [False] * 28, th, 6_000_000)["stop"] is True
    assert decide_run3([0.25] * 32, [True] * 3 + [False] * 29, th, 6_000_000)["stop"] is False
