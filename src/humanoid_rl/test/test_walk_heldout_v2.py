"""Format check for the independent author's held-out walking suite walk_heldout_v2.yaml (brief:
docs/walk_heldout_v2_brief.md). Skipped until the file exists; it never reads results."""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "src/humanoid_rl/eval/walk_heldout_v2.yaml"
pytestmark = pytest.mark.skipif(not V2.exists(), reason="walk_heldout_v2.yaml not written yet (independent author)")


def _load(p):
    return yaml.safe_load(Path(p).read_text())


def test_keys_windows_and_schedules():
    H = _load(V2)
    assert (H["episode_s"], H["walk_window_s"], H["stop_at_s"], H["hold_window_s"]) == (20.0, [4.0, 12.0], 12.0, [14.0, 20.0])
    caps = _load(ROOT / "src/humanoid_safety/config/safety.yaml")["walk"]["max_speed"]
    assert 5 <= len(H["velocity"]) <= 8 and H["velocity"]["stand"] == [[0, 0.0, 0.0, 0.0]]
    signs = set()
    for name, rows in H["velocity"].items():
        if name == "stand":
            continue
        assert [r[0] for r in rows] == [0, 2, 12] and rows[0][1:] == [0.0, 0.0, 0.0] and rows[2][1:] == [0.0, 0.0, 0.0]
        _, vx, vy, wz = rows[1]
        assert wz == 0.0 and abs(vx) <= caps["vx_m_s"] and abs(vy) <= caps["vy_m_s"] and (vx == 0) != (vy == 0)
        signs.add(("x" if vx else "y", 1 if (vx or vy) > 0 else -1))
    assert signs >= {("x", 1), ("x", -1), ("y", 1), ("y", -1)}
    assert any(abs(r[1][1]) + abs(r[1][2]) <= 0.15 for n, r in H["velocity"].items() if n != "stand")


def test_profiles_and_seeds():
    H = _load(V2)
    assert H["upper_body"]["still"] == {"kind": "hold_default"} and 3 <= len(H["upper_body"]) - 1 <= 5
    seeds = list(H["seeds"]["nominal_still"]) + list(H["seeds"]["nominal_moving"]) + list(H["seeds"]["randomised"])
    seeds += [s for p in H["upper_body"].values() for s in p.get("seeds", [])]
    assert len(seeds) == len(set(seeds)) and all(5000 <= s < 6000 for s in seeds)
    assert 8 <= len(H["seeds"]["nominal_still"]) <= 10 and 4 <= len(H["seeds"]["nominal_moving"]) <= 5
    assert 8 <= len(H["seeds"]["randomised"]) <= 10


def test_not_a_copy_of_dev_or_spent():
    H = _load(V2)
    for other in ("walk_heldout.yaml", "walk_dev.yaml"):
        O = _load(ROOT / "src/humanoid_rl/eval" / other)
        moving = {k: v for k, v in H["upper_body"].items() if k != "still"}
        assert not any(v in O["upper_body"].values() for v in moving.values()), f"profile copied from {other}"
