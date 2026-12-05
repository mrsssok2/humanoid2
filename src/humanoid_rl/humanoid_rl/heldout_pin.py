"""Held-out set integrity check (pure Python): before a held-out set is scored, its bytes must match the sha256 pin in
src/humanoid_rl/eval/heldout_pins.yaml, and the file must be committed in git with no local changes. Never prints or
parses the set's content."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
PINS = ROOT / "src/humanoid_rl/eval/heldout_pins.yaml"


class HeldoutPinError(RuntimeError):
    pass


def digest_matches(digest: str, pin: str) -> bool:
    pin = pin.strip().lower()
    if "..." in pin:
        pre, suf = pin.split("...")
        return len(pre) >= 8 and len(suf) >= 4 and digest.startswith(pre) and digest.endswith(suf)
    return len(pin) == 64 and digest == pin


def check(path, pins_file=PINS, root=ROOT, require_git=True) -> str:
    """Returns the full sha256 of `path` if it is pinned, matches and is committed + clean; raises otherwise."""
    path = Path(path).resolve()
    pins = yaml.safe_load(Path(pins_file).read_text()) or {}
    if path.name not in pins:
        raise HeldoutPinError(f"{path.name}: no pin in {pins_file}")
    if not path.is_file():
        raise HeldoutPinError(f"{path}: missing (pull it first)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not digest_matches(digest, str(pins[path.name]["sha256"])):
        raise HeldoutPinError(f"{path.name}: sha256 {digest[:8]}...{digest[-4:]} != pin {pins[path.name]['sha256']}")
    if require_git:
        rel = str(path.relative_to(root))
        if subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", rel], capture_output=True).returncode:
            raise HeldoutPinError(f"{rel}: not committed")
        if subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", rel]).returncode:
            raise HeldoutPinError(f"{rel}: local changes")
    return digest
