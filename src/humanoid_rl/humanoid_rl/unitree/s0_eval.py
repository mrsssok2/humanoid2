"""S0 evaluator: Unitree's pretrained G1 walking policy on a MuJoCo model (CPU), scored against the pre-registered
docs/walk_policy_thresholds.yaml on the held-out set src/humanoid_rl/eval/walk_heldout.yaml.

Two models:
  * 'unitree' - their g1_12dof scene (motor actuators, PD torque computed here exactly as deploy_mujoco.py; upper body
    rigid). Harness check only: if the policy falls there, our runner is wrong, not the policy.
  * 'g1plus'  - our generated G1+ MJCF (31 DoF, position actuators with the same leg kp/kd). The 12 leg targets pass
    through the safety node's LegGate (safety.yaml leg limits + speed caps) at 50 Hz, as deployed; the upper body
    follows the held-out profile through its own position actuators. The policy never writes an upper-body actuator.

One episode = one (condition, schedule, profile, seed). Every number used to judge comes from the yaml files.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml

from humanoid_common.joints import LEG_JOINTS
from humanoid_rl.unitree import policy as up

ROOT = Path(__file__).resolve().parents[4]
HELDOUT = ROOT / "src/humanoid_rl/eval/walk_heldout.yaml"
THRESH = ROOT / "docs/walk_policy_thresholds.yaml"
UNITREE_SCENE = ROOT / "third_party/unitree_rl_gym/resources/robots/g1_description/scene.xml"
G1PLUS = ROOT / "src/humanoid_description/mjcf/g1_plus.xml"
G1STOCK_MJB = ROOT / "rl_runs/live/g1_v4a.mjb"    # v4a's own training model (stock G1, Playground), git-ignored
IMU_IN_PELVIS = np.array([0.04525, 0.0, -0.08339])  # URDF imu_in_pelvis_joint origin = the stock model's site pos
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
N_SUB = 10                       # 0.002 s physics, 50 Hz policy
FALL_Z, FALL_TILT = 0.45, 0.9    # thresholds yaml `fall` definition (same as stage 1)


def load_sets(set_path=None):
    return yaml.safe_load(Path(set_path or HELDOUT).read_text()), yaml.safe_load(THRESH.read_text())


def rank_key(checks):
    """Checkpoint ranking (lower is better): (failed checks, falls, sum of value / limit over numeric checks)."""
    failed = sum(not c["pass_"] for c in checks)
    falls = sum(int(str(c["value"]).split("/")[0]) for c in checks if c["check"].startswith("falls "))
    ratio = 0.0
    for c in checks:
        try:
            v, lim = float(c["value"]), float(c["limit"])
        except (TypeError, ValueError):
            continue
        if lim > 0 and "direction" not in c["check"]:
            ratio += min(v / lim, 10.0) if math.isfinite(v) else 10.0
    return failed, falls, round(ratio, 4)


def schedule(rows, t):
    cur = rows[0]
    for r in rows:
        if t >= r[0]:
            cur = r
    return np.array(cur[1:4], float)


@dataclass
class DR:
    friction: float = 1.0
    mass_scale: float = 1.0
    kp_scale: np.ndarray = field(default_factory=lambda: np.ones(12))
    latency: int = 0
    push_times: tuple = ()
    push_dirs: tuple = ()
    push_speed: float = 0.0

    @classmethod
    def sample(cls, rng, cfg, episode_s):
        t, times, dirs = 0.0, [], []
        while True:
            t += rng.uniform(*cfg["push_every_s"])
            if t >= episode_s:
                break
            times.append(t)
            dirs.append(rng.uniform(0, 2 * np.pi))
        return cls(friction=rng.uniform(*cfg["friction"]), mass_scale=rng.uniform(*cfg["mass_scale"]),
                   kp_scale=rng.uniform(*cfg["kp_scale"], 12),
                   latency=int(rng.integers(cfg["action_latency_steps"][0], cfg["action_latency_steps"][1] + 1)),
                   push_times=tuple(times), push_dirs=tuple(dirs), push_speed=float(cfg["push_speed_m_s"]))


class Robot:
    """MuJoCo model + index maps for the 12 policy joints (and the G1+ upper body)."""

    def __init__(self, kind: str):
        self.kind = kind
        if kind == "g1stock":
            self.model = mujoco.MjModel.from_binary_path(str(G1STOCK_MJB))
        elif kind == "g1pluswalk":                       # S2 / S4 model (needs mujoco_playground: .venv-train)
            from humanoid_rl.walkmodel import load_model
            self.model = load_model()
        else:
            self.model = mujoco.MjModel.from_xml_path(str(UNITREE_SCENE if kind == "unitree" else G1PLUS))
        m = self.model
        m.opt.timestep = 0.002
        self.leg_q = np.array([m.jnt_qposadr[m.joint(n).id] for n in LEG_JOINTS])
        self.leg_v = np.array([m.jnt_dofadr[m.joint(n).id] for n in LEG_JOINTS])
        act_of = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}
        self.leg_a = np.array([act_of[m.joint(n).id] for n in LEG_JOINTS])
        self.motor = kind == "unitree"
        if self.motor:
            self.frc = np.array([m.jnt_actfrcrange[m.joint(n).id] for n in LEG_JOINTS])
        self.up_names, self.up_a, self.up_q = [], np.zeros(0, int), np.zeros(0, int)
        if kind in ("g1plus", "g1stock", "g1pluswalk"):
            from humanoid_rl.disturbance import UPPER_BODY
            self.up_names = list(UPPER_BODY) if kind != "g1stock" else list(UPPER_BODY[:17])   # stock G1: no neck
            self.up_a = np.array([act_of[m.joint(n).id] for n in self.up_names])
            self.up_q = np.array([m.jnt_qposadr[m.joint(n).id] for n in self.up_names])
            if set(self.leg_a) & set(self.up_a):
                raise RuntimeError("leg and upper-body actuators overlap")
            self.kp0 = m.actuator_gainprm[self.leg_a, 0].copy()
        self.pelvis = m.body("pelvis").id
        self.floor = m.geom("floor").id
        foot = {m.body(b).id for b in FOOT_BODIES}
        self.foot_geom = {g for g in range(m.ngeom) if m.geom_bodyid[g] in foot}
        self.mass0, self.inertia0 = m.body_mass.copy(), m.body_inertia.copy()
        self.fric0 = m.geom_friction.copy()

    def apply_dr(self, dr: DR):
        m = self.model
        m.body_mass[:] = self.mass0 * dr.mass_scale
        m.body_inertia[:] = self.inertia0 * dr.mass_scale
        m.geom_friction[:] = self.fric0
        m.geom_friction[:, 0] = dr.friction          # MuJoCo takes the max of the pair: set every geom
        self.kp = up.KP * dr.kp_scale
        if not self.motor:
            m.actuator_gainprm[self.leg_a, 0] = self.kp0 * dr.kp_scale
            m.actuator_biasprm[self.leg_a, 1] = -self.kp0 * dr.kp_scale

    def reset(self, data):
        if self.kind in ("g1plus", "g1stock", "g1pluswalk"):
            key = "stand" if self.kind == "g1plus" else "knees_bent"
            mujoco.mj_resetDataKeyframe(self.model, data, self.model.keyframe(key).id)
        else:                                         # as deploy_mujoco.py: model default state
            mujoco.mj_resetData(self.model, data)
        data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, data)

    def physics_step(self, data, leg_target, up_target):
        if self.motor:
            q, dq = data.qpos[self.leg_q], data.qvel[self.leg_v]
            tau = (leg_target - q) * self.kp - dq * up.KD
            data.ctrl[self.leg_a] = np.clip(tau, self.frc[:, 0], self.frc[:, 1])
        else:
            data.ctrl[self.leg_a] = leg_target
            if len(self.up_a):
                data.ctrl[self.up_a] = up_target
        mujoco.mj_step(self.model, data)

    def q(self, data, names):
        m = self.model
        return np.array([data.qpos[m.jnt_qposadr[m.joint(n).id]] for n in names])

    def qd(self, data, names):
        m = self.model
        return np.array([data.qvel[m.jnt_dofadr[m.joint(n).id]] for n in names])

    def imu(self, data):
        """(linvel, gyro, gravity) at the pelvis IMU point in the pelvis frame (= the stock model's velocimeter / gyro
        sensors at site imu_in_pelvis, which has the pelvis orientation)."""
        R = data.xmat[self.pelvis].reshape(3, 3)
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_XBODY, self.pelvis, v6, 1)  # body frame, local
        w, v = v6[:3], v6[3:] + np.cross(v6[:3], IMU_IN_PELVIS)
        return v, w, R.T @ np.array([0.0, 0.0, -1.0])

    def bad_contact(self, data) -> bool:
        for i in range(data.ncon):
            c = data.contact[i]
            g = (c.geom1, c.geom2)
            if self.floor in g:
                other = g[1] if g[0] == self.floor else g[0]
                if other not in self.foot_geom:
                    return True
        return False


def _yaw(quat):
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _tilt(quat):
    w, x, y, z = quat
    return math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))


def make_gate():
    from humanoid_common.kinematics import URDFModel
    from humanoid_common.paths import G1PL_URDF
    from humanoid_safety.config import load_safety_config
    from humanoid_safety.leg_gate import rl_walk_leg_gate
    cfg = load_safety_config()
    return rl_walk_leg_gate(cfg, URDFModel(G1PL_URDF), rate_hz=1.0 / up.CTRL_DT)


class UnitreeAdapter:
    """Unitree motion.pt (NumPy port): 47-dim obs as deploy_mujoco.py, phase from elapsed time."""
    name = "unitree_motion_pt"

    def __init__(self, pol=None):
        self.pol = pol or up.UnitreeG1Policy()

    def reset(self, rob, data):
        self.pol.reset()
        self.action = np.zeros(12)
        return up.DEFAULT.copy()                     # deploy: physics runs on the default targets before the 1st obs

    def act(self, rob, data, cmd, t):
        obs = up.build_obs(data.qvel[3:6], data.qpos[3:7], cmd, data.qpos[rob.leg_q], data.qvel[rob.leg_v],
                           self.action, t)
        self.action = self.pol(obs)
        return up.targets(self.action), obs


class V4aAdapter:
    """Stage-1 v4a (Playground G1 joystick legs env): 86-dim obs = linvel, gyro, gravity (IMU, pelvis frame), command,
    q - default (29 stock joints), qd (29), last leg action (12), phase clock (cos, sin of 2 feet; 1.375 Hz, frozen at
    [pi, pi] after a step with |command| < 0.01). Obs normalised, MLP swish, tanh; legs = default + 0.5 * a.
    Constants from src/humanoid_rl/config/live_defaults_v4a.json (written from the training env)."""
    name = "stage1_v4a"

    def __init__(self, policy_json=ROOT / "rl_runs/v4a/policy.json",
                 defaults_json=ROOT / "src/humanoid_rl/config/live_defaults_v4a.json", phase_restart=None):
        import json
        from humanoid_rl.runtime.live_obs import PhaseClock
        self._PhaseClock = PhaseClock
        p = json.loads(Path(policy_json).read_text())
        self.W = [np.array(w) for w in p["weights"]]
        self.B = [np.array(b) for b in p["biases"]]
        if p["activation"] not in ("swish", "silu"):
            raise ValueError(p["activation"])
        self.mean, self.std = np.array(p["obs_mean"]), np.array(p["obs_std"])
        d = json.loads(Path(defaults_json).read_text())
        self.joints, self.default = list(d["joints"]), np.array(d["default_pose"])
        if self.joints[:12] != list(LEG_JOINTS):
            raise ValueError("v4a leg order != LEG_JOINTS")
        self.scale, self.gait_freq = float(d["action_scale"]), float(d["gait_freq"])
        # S2 (w1): the env restarts the clock at [0, pi] on the first walk command after a stand
        self.phase_restart = bool(d.get("phase_restart_on_walk", False)) if phase_restart is None else phase_restart
        # S2 w3: input 90 = the integrated heading error the env's reward scores (cfg.walk heading_obs)
        self.heading_obs = bool(d.get("heading_obs", False))
        self.heading_clip = 0.5                               # g1_legs_env v3 heading_err_clip (w1-w3)
        n_in = self.W[0].shape[0]
        if n_in != 3 * 4 + 2 * len(self.joints) + 12 + 4 + int(self.heading_obs):
            raise ValueError(f"policy expects {n_in} inputs; defaults give {len(self.joints)} joints")

    def _mlp(self, x):
        h = (x - self.mean) / self.std
        for k, (w, b) in enumerate(zip(self.W, self.B)):
            h = h @ w + b
            if k < len(self.W) - 1:
                h = h / (1.0 + np.exp(-h))
        return np.tanh(h)

    def reset(self, rob, data):
        self.last = np.zeros(12)                              # a[k-1]
        self.last2 = np.zeros(12)                             # a[k-2]: what the env's obs carries (INC-0077)
        self.prev_phase_obs = None                            # the phase the previous call saw (the env's obs lags one)
        self.prev_still = True
        self.h = 0.0                                          # heading error after the last env-step update
        self.prev_cmd = None                                  # command of the previous call (= of the previous step)
        self.clock = self._PhaseClock(up.CTRL_DT, self.gait_freq, freeze_at_zero_cmd=True)
        t0, _ = self.act(rob, data, np.zeros(3), 0.0)        # Playground: the first action comes from the reset state
        return t0

    def act(self, rob, data, cmd, t):
        # INC-0077: Playground's step() builds obs_{k+1} BEFORE advancing the phase and BEFORE last_act <- a_k, so the
        # obs the policy sees at call k holds a[k-2] and the phase of call k-1 (measured in the S2 env: exact)
        cur = self.clock.obs()
        ph = cur if self.prev_phase_obs is None else self.prev_phase_obs
        self.prev_phase_obs = cur
        lin, gyr, grav = rob.imu(data)
        obs = np.concatenate([lin, gyr, grav, cmd, rob.q(data, self.joints) - self.default, rob.qd(data, self.joints),
                              self.last2, ph])
        if self.heading_obs:
            # env timing (test_walk_w3_runtime): the obs at call k holds h after step k-2's update; step k-1's update
            # (gyro after its physics = now, its command = prev_cmd; 0 if the command changes) happens after the obs
            obs = np.append(obs, self.h)
            if self.prev_cmd is not None:
                h = float(np.clip(self.h + (self.prev_cmd[2] - gyr[2]) * up.CTRL_DT, -self.heading_clip, self.heading_clip))
                self.h = 0.0 if np.any(np.asarray(cmd) != self.prev_cmd) else h
            self.prev_cmd = np.asarray(cmd, float).copy()
        a = self._mlp(obs)
        self.last2, self.last = self.last, a
        self.clock.advance(cmd)
        still = float(np.linalg.norm(cmd)) < 0.01
        if self.phase_restart and self.prev_still and not still:
            self.clock.phase = np.array([0.0, np.pi])
        self.prev_still = still
        return self.default[:12] + self.scale * a, obs


def run_episode(kind, rows, episode_s, ub_spec=None, ub_seed=1000, dr: DR | None = None, gate=True,
                record_obs=False, pol=None, adapter=None):
    """Returns per-policy-step arrays. ub_spec: a walk_heldout.yaml upper_body entry (None = still).
    adapter: UnitreeAdapter (default) or V4aAdapter. The safety gate applies on the G1+ model (the deployed robot)."""
    rob = Robot(kind)
    dr = dr or DR()
    rob.apply_dr(dr)
    data = mujoco.MjData(rob.model)
    rob.reset(data)
    adapter = adapter or UnitreeAdapter(pol)
    T = int(round(episode_s / up.CTRL_DT))
    up_seq = None
    if kind in ("g1plus", "g1stock", "g1pluswalk"):
        from humanoid_rl.disturbance import Generator
        spec = {k: v for k, v in (ub_spec or {"kind": "hold_default"}).items() if k != "seeds"}
        up_seq = Generator(rob.up_names, seed=int(ub_seed), split="eval", **spec).sequence(T + 1, up.CTRL_DT)
    g = make_gate() if (gate and kind in ("g1plus", "g1pluswalk")) else None
    target = adapter.reset(rob, data)
    pending = [np.asarray(target).copy()] * (dr.latency + 1)
    pushes = list(zip(dr.push_times, dr.push_dirs))
    out = {k: [] for k in ("t", "xy", "yaw", "z", "tilt", "fall", "clamped", "cmd", "ub_err")}
    obs_log = []
    fallen = False
    for k in range(T):
        u = up_seq[k] if up_seq is not None else None
        for _ in range(N_SUB):
            rob.physics_step(data, pending[0], u)
        t = (k + 1) * up.CTRL_DT
        while pushes and t >= pushes[0][0]:
            _, a = pushes.pop(0)
            data.qvel[0] += dr.push_speed * math.cos(a)
            data.qvel[1] += dr.push_speed * math.sin(a)
        cmd = schedule(rows, t)
        quat = data.qpos[3:7].copy()
        want, obs = adapter.act(rob, data, cmd, t)
        if record_obs:
            obs_log.append(obs)
        clamped = False
        if g is not None:
            meas = dict(zip(LEG_JOINTS, data.qpos[rob.leg_q]))
            res = g.step(dict(zip(LEG_JOINTS, want)), t, t, meas, True)
            clamped = res.status != "ok"
            want = np.array([res.q[n] for n in LEG_JOINTS])
        pending = pending[1:] + [want]
        z, tilt = float(data.xpos[rob.pelvis][2]), _tilt(quat)
        fallen = fallen or z < FALL_Z or tilt > FALL_TILT or rob.bad_contact(data)
        out["t"].append(t)
        out["xy"].append(data.qpos[0:2].copy())
        out["yaw"].append(_yaw(quat))
        out["z"].append(z)
        out["tilt"].append(tilt)
        out["fall"].append(fallen)
        out["clamped"].append(clamped)
        out["cmd"].append(cmd)
        out["ub_err"].append(data.qpos[rob.up_q] - u if u is not None else np.zeros(0))
        if fallen:
            break
    res = {k: np.asarray(v) for k, v in out.items()}
    if record_obs:
        res["obs"] = np.asarray(obs_log)
    return res


# ---------------------------------------------------------------------------------------------------------- scoring
def gait_velocity(r, half=20):
    """Pelvis xy displacement over one gait period (0.8 s = 40 steps, centred) / 0.8, in the pelvis heading frame."""
    xy, yaw, n = r["xy"], r["yaw"], len(r["t"])
    v = np.full((n, 2), np.nan)
    for k in range(half, n - half):
        w = (xy[k + half] - xy[k - half]) / (2 * half * up.CTRL_DT)
        c, s = math.cos(yaw[k]), math.sin(yaw[k])
        v[k] = (c * w[0] + s * w[1], -s * w[0] + c * w[1])
    return v


def score_episode(r, H, rows):
    t, n = r["t"], len(r["t"])
    fell = bool(r["fall"][-1])
    res = dict(fell=fell, steps=n, clamp_frac=float(np.mean(r["clamped"])) if n else 0.0)
    if r["ub_err"].size:
        res["ub_rms"] = float(np.sqrt(np.mean(r["ub_err"] ** 2)))
    if fell:
        res["fall_t"] = float(t[-1])
        return res
    v = gait_velocity(r)
    speed = np.linalg.norm(v, axis=1)
    walk_cmd = schedule(rows, H["walk_window_s"][0])
    res["heading_drift"] = float(abs(math.remainder(r["yaw"][-1] - r["yaw"][0], math.tau)))
    if np.any(walk_cmd[:2] != 0):
        w = (t >= H["walk_window_s"][0]) & (t <= H["walk_window_s"][1]) & ~np.isnan(v[:, 0])
        ax = 0 if walk_cmd[0] != 0 else 1
        mean_ax = float(np.mean(v[w, ax]))
        res["mean_v_cmd_axis"] = mean_ax
        res["direction_ok"] = bool(np.sign(mean_ax) == np.sign(walk_cmd[ax]) and abs(mean_ax) >= 0.5 * abs(walk_cmd[ax]))
        res["vx_rms"] = float(np.sqrt(np.mean((v[w, 0] - walk_cmd[0]) ** 2)))
        res["vy_rms"] = float(np.sqrt(np.mean((v[w, 1] - walk_cmd[1]) ** 2)))
        after = (t >= H["stop_at_s"]) & ~np.isnan(speed)
        ta, sa = t[after], speed[after]
        above = np.nonzero(sa >= 0.05)[0]
        # settle = earliest time after which the gait-period speed STAYS below 0.05 m/s (to the end of the data)
        res["settle_s"] = float(0.0 if len(above) == 0 else (ta[above[-1] + 1] - H["stop_at_s"]
                                                             if above[-1] + 1 < len(ta) else np.inf))
        first = np.nonzero(sa < 0.05)[0]
        res["first_below_s"] = float(ta[first[0]] - H["stop_at_s"]) if len(first) else float("inf")
        i0 = int(np.searchsorted(t, H["hold_window_s"][0] - 1e-9))
        res["hold_drift_m"] = float(np.linalg.norm(r["xy"][-1] - r["xy"][i0]))
    else:
        res["stand_drift_m"] = float(np.linalg.norm(r["xy"][-1] - r["xy"][0]))
        res["mean_speed"] = float(np.nanmean(speed))
    return res


def verdict(results, Th):
    """results: list of dict(condition, schedule, profile, seed, **score). Returns (checks, all_pass)."""
    def sel(cond):
        return [r for r in results if r["condition"] == cond]
    checks = []

    def add(name, value, limit, ok):
        checks.append(dict(check=name, value=value, limit=limit, pass_=bool(ok)))

    for cond, key in (("nominal_still", "nominal_still_max_falls"), ("nominal_moving", "nominal_moving_max_falls")):
        f = sum(r["fell"] for r in sel(cond))
        add(f"falls {cond}", f"{f}/{len(sel(cond))}", Th["fall"][key], f <= Th["fall"][key])
    rnd = sel("randomised")
    if rnd:
        rate = sum(r["fell"] for r in rnd) / len(rnd)
        add("fall rate randomised", round(rate, 4), Th["fall"]["randomised_max_fall_rate"],
            rate <= Th["fall"]["randomised_max_fall_rate"])
    V, S = Th["velocity"], Th["stop"]
    for cond, kx, ky in (("nominal_still", "vx_rms_max_m_s", "vy_rms_max_m_s"),
                         ("nominal_moving", "moving_vx_rms_max_m_s", "moving_vy_rms_max_m_s")):
        walk = [r for r in sel(cond) if r["schedule"] != "stand"]
        ok_walk = [r for r in walk if not r["fell"]]
        frac = sum(r.get("direction_ok", False) for r in walk) / max(len(walk), 1)
        add(f"direction correct {cond}", round(frac, 4), V["direction_correct_fraction_min"],
            frac >= V["direction_correct_fraction_min"])
        mx = max((r["vx_rms"] for r in ok_walk), default=float("nan"))
        my = max((r["vy_rms"] for r in ok_walk), default=float("nan"))
        add(f"vx rms max {cond}", round(mx, 4), V[kx], mx <= V[kx])
        add(f"vy rms max {cond}", round(my, 4), V[ky], my <= V[ky])
        hd = max((r["heading_drift"] for r in sel(cond) if not r["fell"]), default=float("nan"))
        add(f"heading drift max {cond}", round(hd, 4), V["heading_drift_max_rad"], hd <= V["heading_drift_max_rad"])
        st = max((r["settle_s"] for r in ok_walk), default=float("nan"))
        add(f"stop settle max {cond}", round(st, 3), S["settle_s_max"], st <= S["settle_s_max"])
        hdm = max((r["hold_drift_m"] for r in ok_walk), default=float("nan"))
        add(f"stop hold drift max {cond}", round(hdm, 4), S["hold_drift_max_m"], hdm <= S["hold_drift_max_m"])
        sd = max((r["stand_drift_m"] for r in sel(cond) if r["schedule"] == "stand" and not r["fell"]),
                 default=float("nan"))
        add(f"stand drift max {cond}", round(sd, 4), Th["stand"]["drift_max_m"], sd <= Th["stand"]["drift_max_m"])
        cl = float(np.mean([r["clamp_frac"] for r in sel(cond)])) if sel(cond) else float("nan")
        add(f"leg clamp fraction {cond}", round(cl, 4), Th["safety"]["leg_clamp_frame_fraction_max"],
            cl <= Th["safety"]["leg_clamp_frame_fraction_max"])
    ub = [r["ub_rms"] for r in sel("nominal_moving") if "ub_rms" in r]
    if ub:
        add("upper-body tracking rms max (moving)", round(max(ub), 4), Th["safety"]["upper_body_tracking_rms_max_rad"],
            max(ub) <= Th["safety"]["upper_body_tracking_rms_max_rad"])
    return checks, all(c["pass_"] for c in checks)


def cases(H):
    """Every held-out episode: (condition, schedule, profile, seed, ub_seed, randomised).
    ub_seed: the profile's own seed list (random_goals) indexed by the episode's position in its seed list; scripted
    profiles are deterministic and take the episode seed."""
    def ub_seed(p, i, seed):
        lst = H["upper_body"][p].get("seeds")
        return lst[i % len(lst)] if lst else seed
    out = []
    for s in H["velocity"]:
        for i, seed in enumerate(H["seeds"]["nominal_still"]):
            out.append(("nominal_still", s, "still", seed, ub_seed("still", i, seed), False))
    for p in H["upper_body"]:
        if p == "still":
            continue
        for s in H["velocity"]:
            for i, seed in enumerate(H["seeds"]["nominal_moving"]):
                out.append(("nominal_moving", s, p, seed, ub_seed(p, i, seed), False))
    for p in ("still", "random_goals"):
        for s in H["velocity"]:
            for i, seed in enumerate(H["seeds"]["randomised"]):
                out.append(("randomised", s, p, seed, ub_seed(p, i, seed), True))
    return out
