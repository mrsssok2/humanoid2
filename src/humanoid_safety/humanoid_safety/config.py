"""Safety clamps loaded from config/safety.yaml (pure Python). Fails closed: any bad value raises ValueError."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

GROUPS = ("shoulder", "elbow", "wrist", "waist", "neck")
_KEYS = ("joint_limit_overrides", "velocity_caps_rad_s", "default_velocity_cap_rad_s", "approach_speed_fraction", "walk", "legs", "full_body",
         "rl_walk_policy_legs")
_FB_KEYS = ("max_speed_xy_m_s", "max_speed_z_m_s", "max_ang_speed_rad_s", "max_roll_rad", "max_yaw_rad",
            "z_range_m", "stale_timeout_s")
_LEG_GROUPS = ("hip", "knee", "ankle")
_LEG_TYPES = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_WALK_AXES = ("vx_m_s", "vy_m_s", "wz_rad_s")


def _default_path() -> Path:
    src = Path(__file__).resolve().parents[1] / "config/safety.yaml"
    if src.exists():
        return src
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("humanoid_safety")) / "config/safety.yaml"
    except Exception:  # noqa: BLE001
        return src


DEFAULT_SAFETY_CONFIG = _default_path()


@dataclass(frozen=True)
class SafetyConfig:
    joint_limits: dict = field(default_factory=dict)      # joint -> (lower | None, upper | None)
    velocity_caps: dict = field(default_factory=dict)     # group -> rad/s
    default_velocity_cap: float = 0.0
    approach_speed_fraction: float = 0.0
    walk_max_speed: tuple = (0.0, 0.0, 0.0)               # (vx m/s, vy m/s, wz rad/s), kinematic walking MVP
    walk_request_timeout_s: float = 0.0
    leg_velocity_caps: dict = field(default_factory=dict)   # hip | knee | ankle -> rad/s (kinematic leg animation)
    leg_stale_timeout_s: float = 0.0
    leg_limits: dict = field(default_factory=dict)          # leg joint -> (lower | None, upper | None), tighten-only
    full_body: dict = field(default_factory=dict)           # base pose gate (full-body emulator v2)
    source: str = ""
    rl_walk_leg_caps: dict = field(default_factory=dict)    # leg joint -> rad/s; flag rl_walk_policy ONLY (URDF values)
    rl_walk_leg_effort: dict = field(default_factory=dict)  # leg joint -> N m;   flag rl_walk_policy ONLY (URDF values)

    def vcap(self, joint: str) -> float:
        for g, v in self.velocity_caps.items():
            if g in joint:
                return v
        return self.default_velocity_cap


def _pos(name, v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {v!r}") from None
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {v!r}")
    return x


def load_safety_config(path=None, known_joints=None) -> SafetyConfig:
    path = Path(path or DEFAULT_SAFETY_CONFIG)
    d = yaml.safe_load(path.read_text()) or {}
    if not isinstance(d, dict):
        raise ValueError(f"{path}: not a mapping")
    missing = [k for k in _KEYS if k not in d]
    extra = sorted(set(d) - set(_KEYS))
    if missing or extra:
        raise ValueError(f"{path}: missing keys {missing}, unknown keys {extra}")
    caps = d["velocity_caps_rad_s"]
    if not isinstance(caps, dict) or set(caps) != set(GROUPS):
        raise ValueError(f"velocity_caps_rad_s must have exactly the groups {GROUPS}, got {caps!r}")
    caps = {g: _pos(f"velocity cap {g}", caps[g]) for g in GROUPS}
    if known_joints is None:
        from .trajectory_filter import UPPER_BODY_JOINTS as known_joints
    lims = {}
    for j, pair in (d["joint_limit_overrides"] or {}).items():
        if j not in known_joints:
            raise ValueError(f"joint_limit_overrides: unknown joint {j!r}")
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"joint_limit_overrides[{j}] must be [lower|null, upper|null]")
        lo, hi = (None if v is None else float(v) for v in pair)
        if any(v is not None and not math.isfinite(v) for v in (lo, hi)) or (lo is not None and hi is not None and lo >= hi):
            raise ValueError(f"joint_limit_overrides[{j}] invalid: {pair!r}")
        lims[j] = (lo, hi)
    frac = _pos("approach_speed_fraction", d["approach_speed_fraction"])
    if frac > 1:
        raise ValueError(f"approach_speed_fraction must be in (0, 1], got {frac}")
    w = d["walk"]
    if not isinstance(w, dict) or set(w) != {"max_speed", "request_timeout_s"} or not isinstance(w["max_speed"], dict) \
            or set(w["max_speed"]) != set(_WALK_AXES):
        raise ValueError(f"walk must be {{max_speed: {{{', '.join(_WALK_AXES)}}}, request_timeout_s}}, got {w!r}")
    wmax = tuple(_pos(f"walk.max_speed.{a}", w["max_speed"][a]) for a in _WALK_AXES)
    lg = d["legs"]
    if not isinstance(lg, dict) or set(lg) != {"velocity_caps_rad_s", "stale_timeout_s", "joint_limit_overrides"} \
            or not isinstance(lg["velocity_caps_rad_s"], dict) or set(lg["velocity_caps_rad_s"]) != set(_LEG_GROUPS):
        raise ValueError(f"legs must be {{velocity_caps_rad_s: {{{', '.join(_LEG_GROUPS)}}}, stale_timeout_s, "
                         f"joint_limit_overrides}}, got {lg!r}")
    lcaps = {g: _pos(f"legs.velocity_caps_rad_s.{g}", lg["velocity_caps_rad_s"][g]) for g in _LEG_GROUPS}
    from humanoid_common.joints import LEG_JOINTS
    llims = {}
    for j, pair in (lg["joint_limit_overrides"] or {}).items():
        if j not in LEG_JOINTS or not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"legs.joint_limit_overrides[{j!r}] invalid: {pair!r}")
        lo, hi = (None if v is None else float(v) for v in pair)
        if any(v is not None and not math.isfinite(v) for v in (lo, hi)) or (lo is not None and hi is not None and lo >= hi):
            raise ValueError(f"legs.joint_limit_overrides[{j}] invalid: {pair!r}")
        llims[j] = (lo, hi)
    return SafetyConfig(lims, caps, _pos("default_velocity_cap_rad_s", d["default_velocity_cap_rad_s"]), frac,
                        wmax, _pos("walk.request_timeout_s", w["request_timeout_s"]), lcaps,
                        _pos("legs.stale_timeout_s", lg["stale_timeout_s"]), llims, _full_body(d["full_body"]), str(path),
                        *_rl_walk_legs(d["rl_walk_policy_legs"]))


def _rl_walk_legs(rw):
    """rl_walk_policy_legs -> ({leg joint: rad/s}, {leg joint: N m}), per joint type expanded to both legs."""
    from humanoid_common.joints import LEG_JOINTS
    if not isinstance(rw, dict) or set(rw) != {"velocity_caps_rad_s", "effort_limits_nm"}:
        raise ValueError(f"rl_walk_policy_legs must be {{velocity_caps_rad_s, effort_limits_nm}}, got {rw!r}")
    out = []
    for key in ("velocity_caps_rad_s", "effort_limits_nm"):
        v = rw[key]
        if not isinstance(v, dict) or set(v) != set(_LEG_TYPES):
            raise ValueError(f"rl_walk_policy_legs.{key} must have exactly {_LEG_TYPES}, got {v!r}")
        per_type = {t: _pos(f"rl_walk_policy_legs.{key}.{t}", v[t]) for t in _LEG_TYPES}
        out.append({n: per_type[next(t for t in _LEG_TYPES if f"_{t}_joint" in n)] for n in LEG_JOINTS})
    return out


def _full_body(fb):
    if not isinstance(fb, dict) or set(fb) != set(_FB_KEYS):
        raise ValueError(f"full_body must have exactly {_FB_KEYS}, got {fb!r}")
    out = {k: _pos(f"full_body.{k}", fb[k]) for k in _FB_KEYS if k != "z_range_m"}
    zr = fb["z_range_m"]
    try:
        lo, hi = (float(v) for v in zr)
    except (TypeError, ValueError):
        raise ValueError(f"full_body.z_range_m must be [down, up], got {zr!r}") from None
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < 0 < hi):
        raise ValueError(f"full_body.z_range_m must have down < 0 < up, got {zr!r}")
    out["z_range_m"] = [lo, hi]
    return out
