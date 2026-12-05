"""The humanoid2 walking held-out set + thresholds are well-formed (pre-registered 2026-12-05, before any run)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
H = yaml.safe_load((ROOT / "src/humanoid_rl/eval/walk_heldout.yaml").read_text())
T = yaml.safe_load((ROOT / "docs/walk_policy_thresholds.yaml").read_text())


def test_schedules_within_walk_caps_and_no_turning():
    caps = yaml.safe_load((ROOT / "src/humanoid_safety/config/safety.yaml").read_text())["walk"]["max_speed"]
    assert set(H["velocity"]) == {"stand", "forward", "backward", "left", "right"}
    for rows in H["velocity"].values():
        for t, vx, vy, wz in rows:
            assert abs(vx) <= caps["vx_m_s"] and abs(vy) <= caps["vy_m_s"] and wz == 0.0
        assert rows[-1][1:] == [0.0, 0.0, 0.0]          # every episode ends at zero command (stop test)


def test_seeds_reserved_and_disjoint():
    s = H["seeds"]
    all_seeds = s["nominal_still"] + s["nominal_moving"] + s["randomised"] + H["upper_body"]["random_goals"]["seeds"]
    assert len(all_seeds) == len(set(all_seeds)) and all(3000 <= x < 4000 for x in all_seeds)


def test_thresholds_present():
    assert T["parity"]["max_abs_action_diff"] <= 1e-4
    assert T["fall"]["nominal_still_max_falls"] == 0 and T["fall"]["nominal_moving_max_falls"] == 0
    assert T["velocity"]["direction_correct_fraction_min"] == 1.0
    assert T["stop"]["settle_s_max"] <= 1.5 and T["sim"]["leg_targets_through_safety"] is True
    assert T["gazebo_viewer"]["caption"] == "physics in MuJoCo, Gazebo as viewer"
