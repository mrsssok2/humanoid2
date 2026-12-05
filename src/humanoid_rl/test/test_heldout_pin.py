"""Scoring refuses a held-out set whose bytes do not match the pinned sha256 (heldout_pin.py, walk_s0.py gate)."""
import hashlib
from pathlib import Path

import pytest

from humanoid_rl.heldout_pin import HeldoutPinError, check, digest_matches

ROOT = Path(__file__).resolve().parents[3]


def test_digest_matching():
    d = hashlib.sha256(b"x").hexdigest()
    assert digest_matches(d, d) and digest_matches(d, f"{d[:8]}...{d[-4:]}")
    assert not digest_matches(d, f"{d[:8]}...0000") and not digest_matches(d, d[:63] + "0")
    assert not digest_matches(d, f"{d[:3]}...{d[-4:]}")                  # too short to mean anything


def test_check_refuses_changed_or_unpinned(tmp_path):
    f = tmp_path / "walk_heldout_v2.yaml"
    f.write_bytes(b"a: 1\n")
    d = hashlib.sha256(b"a: 1\n").hexdigest()
    pins = tmp_path / "pins.yaml"
    pins.write_text(f'walk_heldout_v2.yaml: {{sha256: "{d[:8]}...{d[-4:]}"}}\n')
    assert check(f, pins, require_git=False) == d
    f.write_bytes(b"a: 2\n")
    with pytest.raises(HeldoutPinError):
        check(f, pins, require_git=False)
    with pytest.raises(HeldoutPinError):
        check(tmp_path / "other.yaml", pins, require_git=False)


def test_v2_pin_recorded_and_scoring_checks_it():
    import yaml
    pins = yaml.safe_load((ROOT / "src/humanoid_rl/eval/heldout_pins.yaml").read_text())
    assert pins["walk_heldout_v2.yaml"]["sha256"] == "128d87ff89f70178d1b1d4bba5de01e6d252707ca498be36c789fa9d0b55fd50"   # full digest (user, d4c4b66)
    s = (ROOT / "scripts/walk_s0.py").read_text()
    assert "heldout_pin.check(" in s and "HELDOUT_PINNED" in s
