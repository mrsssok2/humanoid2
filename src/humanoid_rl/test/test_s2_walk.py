"""S2 plumbing: cloud script cost guards (host), G1+ walk model + runtime defaults (needs mujoco_playground: .venv-train)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def test_box_script_cost_stops():
    s = (ROOT / "scripts/cloud_run_walk.sh").read_text()
    assert "APPROVED_INR=300" in s and '-le 300 ]' in s                      # S2 approval, not raisable by a flag
    assert s.count("cloud_cost.py") == 2 and '--cap-inr "$APPROVED_INR"' in s and '--spent-inr "$SPENT_INR"' in s
    assert "approved = min(approved, float(sys.argv[6]) - float(sys.argv[7]))" in s     # money stop <= shared cap left
    assert "[y/N]" in s and "timeout --signal=INT" in s                       # asks, then a money stop
    assert "walk_heldout_v2" not in s.split("\n# 3.")[1]                       # the held-out suite never runs on the box
    assert "walk_dev.yaml" in (ROOT / "scripts/walk_select.py").read_text()
    assert "humanoid2" in s and "mrsssok2/humanoid.git" not in s


def test_dev_set_seeds_are_dev_range():
    import yaml
    d = yaml.safe_load((ROOT / "src/humanoid_rl/eval/walk_dev.yaml").read_text())
    seeds = [x for v in d["seeds"].values() for x in v] + [x for p in d["upper_body"].values() for x in p.get("seeds", [])]
    assert all(2000 <= x < 3000 for x in seeds)


def test_walk_model_matches_urdf_and_defaults():
    pytest.importorskip("mujoco_playground")
    from humanoid_rl.walkmodel import build_model, summary, urdf_tables
    from humanoid_common.joints import LEG_JOINTS
    m, _ = build_model()
    s = summary(m)
    assert s["nq"] == 38 and s["nu"] == 31 and abs(s["total_mass"] - s["urdf_total_mass"]) < 1e-3
    eff = urdf_tables()[1]
    assert s["leg_force"] == [eff[n]["effort"] for n in LEG_JOINTS]
    d = json.loads((ROOT / "src/humanoid_rl/config/walk_defaults_w1.json").read_text())
    assert d["joints"] == s["joints"] and d["joints"][:12] == list(LEG_JOINTS)
    assert d["phase_restart_on_walk"] is True and len(d["default_pose"]) == 31
