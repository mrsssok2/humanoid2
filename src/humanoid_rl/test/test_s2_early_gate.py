"""PRE-REGISTERED (2026-12-06, user decision; committed BEFORE the gate code and the S2 run 2): the early-stop rule of
S2 run 2 (docs/walk_policy_thresholds.yaml s2_run2_early_stop). The gate code (humanoid_rl.train.s2_gate) must use
these numbers and this decision; changing them needs its own commit with a reason, before the run."""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
TH = yaml.safe_load((ROOT / "docs/walk_policy_thresholds.yaml").read_text())["s2_run2_early_stop"]


def test_thresholds_are_the_pre_registered_ones():
    assert TH["at_steps"] == 40_000_000 and TH["episodes"] == 32 and TH["episode_s"] == 10.0
    assert TH["command"] == [0.3, 0.0, 0.0]
    assert TH["min_forward_speed_mps"] == 0.1 and TH["max_fall_rate"] == 0.5


def test_decision():
    from humanoid_rl.train.s2_gate import decide, load_thresholds
    th = load_thresholds()
    assert th == TH
    ok = decide([0.2] * 32, [False] * 32, th)
    assert ok["stop"] is False and abs(ok["mean_forward_speed_mps"] - 0.2) < 1e-9 and ok["fall_rate"] == 0.0
    assert decide([0.09] * 32, [False] * 32, th)["stop"] is True                 # too slow
    assert decide([0.1] * 32, [False] * 32, th)["stop"] is False                 # boundary: not < 0.1
    assert decide([0.3] * 32, [True] * 17 + [False] * 15, th)["stop"] is True    # 53 % falls
    assert decide([0.3] * 32, [True] * 16 + [False] * 16, th)["stop"] is False   # 50 %: not > 0.5
    r = decide([0.3] * 16 + [-0.3] * 16, [False] * 32, th)                       # walking backwards does not count
    assert r["stop"] is True and abs(r["mean_forward_speed_mps"]) < 1e-9
    with pytest.raises(ValueError):
        decide([0.2] * 31, [False] * 31, th)                                      # wrong episode count


def test_due_once_at_the_first_checkpoint_past_the_step():
    from humanoid_rl.train.s2_gate import due
    at = 40_000_000
    assert not due(35_000_000, at, done=False)
    assert due(40_370_000, at, done=False)
    assert not due(45_000_000, at, done=True)
