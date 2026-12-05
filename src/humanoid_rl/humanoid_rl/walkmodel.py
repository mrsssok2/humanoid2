"""G1+ WALKING model for S2 training (MJX / warp) AND the S2 gate + S4 physics (plain CPU MuJoCo): one model for all three.

Built from MuJoCo Playground's G1 feet-only flat-terrain scene (Menagerie unitree_g1, BSD-3; Playground Apache-2.0),
so every name the Playground joystick env reads (sites, sensors, foot / shin / thigh / hand geoms, keyframes) exists,
and only the feet collide with the floor (cheap MJX contacts). Changed to G1+ (src/humanoid_description/urdf/upstream/
g1_pl.urdf, BSD-3):
  * every body that exists in both: mass, CoM and inertia from the G1+ URDF (torso 7.82 -> 7.44 kg, wrists, ...);
  * G1+ links Playground lacks are added with their URDF inertia: head_base_link (fixed), neck_pitch_link + head_link
    with the 2 neck hinges (pitch, yaw: position actuators, G1+ MJCF neck gains), logo / handle / rubber hands (fixed);
  * joint ranges = URDF limits tightened by safety.yaml (humanoid_rl.mjcf.expected_limits, the safety node's envelope);
  * actuator force limits = the G1+ URDF efforts (legs: safety.yaml rl_walk_policy_legs.effort_limits_nm, INC-0074);
  * keyframes extended with the neck at 0.
Never hand-edit an output; regenerate. Needs mujoco_playground (the .venv-train / box venv)."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from humanoid_rl.mjcf import GAINS, expected_limits

ROOT = Path(__file__).resolve().parents[3]
URDF = ROOT / "src/humanoid_description/urdf/upstream/g1_pl.urdf"
NECK = ("neck_pitch_joint", "neck_yaw_joint")          # qpos order: pitch (parent) then yaw
EXTRA_FIXED = ("head_base_link", "logo_link", "handle_link", "left_rubber_hand", "right_rubber_hand")


def _floats(s, n=3):
    v = [float(x) for x in (s or "").split()]
    return v if v else [0.0] * n


def _quat_rpy(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2),
                              math.sin(y / 2))
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy]


def urdf_tables(path=URDF):
    r = ET.parse(path).getroot()
    links, joints = {}, {}
    for L in r.iter("link"):
        i = L.find("inertial")
        if i is None:
            continue
        o, I = i.find("origin"), i.find("inertia").attrib
        links[L.get("name")] = dict(
            mass=float(i.find("mass").get("value")),
            ipos=_floats(o.get("xyz") if o is not None else None), iquat=_quat_rpy(_floats(o.get("rpy") if o is not None else None)),
            full=[float(I[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")])
    for j in r.iter("joint"):
        o, a, lim = j.find("origin"), j.find("axis"), j.find("limit")
        joints[j.get("name")] = dict(
            type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
            pos=_floats(o.get("xyz") if o is not None else None), quat=_quat_rpy(_floats(o.get("rpy") if o is not None else None)),
            axis=_floats(a.get("xyz") if a is not None else None) if a is not None else [1.0, 0.0, 0.0],
            effort=float(lim.get("effort")) if lim is not None and lim.get("effort") else None)
    return links, joints


def _principal(li):
    """URDF inertia (in the inertial frame given by origin rpy) -> (diag, quat) of the principal axes in the body frame."""
    ixx, iyy, izz, ixy, ixz, iyz = li["full"]
    I = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.array(li["iquat"]))
    R = R.reshape(3, 3)
    w, V = np.linalg.eigh(R @ I @ R.T)
    if np.linalg.det(V) < 0:
        V[:, 0] = -V[:, 0]
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, V.flatten())
    return w, q


def _set_inertia(body, li):
    d, q = _principal(li)
    body.mass = li["mass"]
    body.ipos = li["ipos"]
    body.iquat = q
    body.inertia = d
    body.explicitinertial = True


def _gain(name):
    return next((kp, kv) for key, kp, kv in GAINS if key in name)


def build_spec():
    from mujoco_playground._src.locomotion.g1 import base
    from mujoco_playground._src.locomotion.g1 import g1_constants as consts
    assets = base.get_assets()
    inc = {k: v for k, v in assets.items() if k.endswith(".xml")}
    spec = mujoco.MjSpec.from_string(consts.FEET_ONLY_FLAT_TERRAIN_XML.read_text(), include=inc, assets=assets)
    links, joints = urdf_tables()
    bodies = {b.name: b for b in spec.bodies}
    for n, b in bodies.items():
        if n in links:
            _set_inertia(b, links[n])
    # G1+ links Playground does not have: fixed children with URDF inertia, then the 2-DoF neck
    for n in EXTRA_FIXED:
        j = next(v for v in joints.values() if v["child"] == n)
        if j["type"] != "fixed" or j["parent"] not in bodies:
            raise ValueError(f"{n}: expected a fixed joint to an existing body, got {j}")
        b = bodies[j["parent"]].add_body(name=n, pos=j["pos"], quat=j["quat"])
        _set_inertia(b, links[n])
        bodies[n] = b
    lim = expected_limits()
    for jn in NECK:
        j = joints[jn]
        b = bodies[j["parent"]].add_body(name=j["child"], pos=j["pos"], quat=j["quat"])
        _set_inertia(b, links[j["child"]])
        b.add_joint(name=jn, type=mujoco.mjtJoint.mjJNT_HINGE, axis=j["axis"], range=list(lim[jn]), armature=0.01)
        bodies[j["child"]] = b
        kp, kv = _gain(jn)
        a = spec.add_actuator(name=jn.replace("_joint", ""), target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=kv)
        a.ctrlrange, a.ctrllimited = list(lim[jn]), True
    # ranges (safety envelope) and URDF efforts for every actuated joint
    for jt in spec.joints:
        if jt.name in lim:
            jt.range = list(lim[jt.name])
    for a in spec.actuators:
        jn = a.target
        if jn in lim:
            a.ctrlrange, a.ctrllimited = list(lim[jn]), True
        eff = joints[jn]["effort"]
        a.forcerange, a.forcelimited = [-eff, eff], True
    for k in spec.keys:
        k.qpos = list(k.qpos) + [0.0] * len(NECK)
        if len(k.ctrl):
            k.ctrl = list(k.ctrl) + [0.0] * len(NECK)
    return spec, assets


def build_model():
    spec, assets = build_spec()
    m = spec.compile()
    return m, spec


def load_model(xml_path=None):
    """The model for CPU MuJoCo (gate / S4): from a generated XML + Playground's assets, or freshly built."""
    if xml_path is None:
        return build_model()[0]
    from mujoco_playground._src.locomotion.g1 import base
    return mujoco.MjModel.from_xml_string(Path(xml_path).read_text(), assets=base.get_assets())


def summary(m) -> dict:
    names = [m.joint(i).name for i in range(1, m.njnt)]
    return dict(total_mass=float(m.body_subtreemass[1]), nq=int(m.nq), nu=int(m.nu), joints=names,
                leg_force=[float(m.actuator_forcerange[i, 1]) for i in range(12)],
                urdf_total_mass=float(sum(v["mass"] for v in urdf_tables()[0].values())))
