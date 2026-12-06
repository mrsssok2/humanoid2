"""Playground 0.2.0 (MJX / JAX) training env: STOCK G1 joystick with a LEGS-ONLY policy + upper-body disturbances.

Design 2026-11-29: the policy outputs 12 leg actions. The 17 upper-body joints of the stock G1 (waist 3, arms 14; the
stock model has no neck) follow a disturbance process, exactly like the webcam copy will drive them live:
  mode 0 hold      : upper body at the default pose (plain walking),
  mode 1 random    : per-joint random goals inside the safety.yaml-tightened limits, approached at 20-100 % of the
                     safety.yaml speed caps, re-sampled every ~0.5-2 s,
  mode 2 clips     : upper-body channels of retargeted TRAINING mocap clips (CMU, held-out subjects excluded), slowed
                     under the caps beforehand (optional bank; without one, mode 2 falls back to mode 1).
The same `disturbance.step` (speed- and range-limited) runs here in jax.numpy and on the host in numpy.
Leg-only regularisers: pose / stand-still / action-rate costs use the 12 leg joints (the policy can't move the rest).
Imports jax / playground: training machines only (Colab / RunPod, or a CPU venv for the smoke test), never .venv.
"""
from __future__ import annotations

import jax
import jax.numpy as jp
import numpy as np
from mujoco import mjx
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.g1 import joystick as g1j

from .. import disturbance as dist
from ..mjcf import expected_limits


def default_config(variant: str = "v1"):
    cfg = g1j.default_config()
    cfg.upper_body = dict(mode_probs=[0.2, 0.6, 0.2], hold_s=[0.5, 2.0], speed_fraction=[0.2, 1.0],
                          external=False)   # external=True (eval): info["ub_target"] is set by the caller each step
    # stage-1 v2 switches (INC-0047 / INC-0048); v1 = all off = the policy trained on Colab 2026-11-29
    cfg.v2 = dict(wrist_kp=None, freeze_phase_at_zero_cmd=False, phase_reward_command_only=False, zero_cmd_prob=0.1)
    cfg.reward_config.scales["stand_vel"] = 0.0
    # stage-1 v3 switches (INC-0052 / INC-0053); off for v1 / v2. None of them touches the observation (v2 -> v3 warm start)
    cfg.v3 = dict(pure_turn_prob=0.0, long_hold_prob=0.0, long_hold_s=8.0, heading_err_clip=0.5, heading_sigma=0.1,
                  anchor_clip_m=1.0)
    for k in ("tracking_heading", "stand_anchor", "yaw_rate_change"):
        cfg.reward_config.scales[k] = 0.0
    # stage-1 v4 terms (INC-0057..0060); 0 for v1-v3. None touches the observation (v3 -> v4 warm start)
    cfg.v4 = dict(feet_min_dist=0.15, ang_hard_k=10.0, ang_hard_lin=0.2)
    for k in ("feet_distance", "tracking_ang_vel_hard", "hip_pos_sq", "foot_contact_vel"):
        cfg.reward_config.scales[k] = 0.0
    # stage-1 v7 terms (plan section 27; tests test_stage1_v7.py); 0 for v1-v4. None touches the observation (v4a -> v7)
    cfg.v7 = dict(leg_speed_sigma=1.0, path_sigma=0.25, path_clip_m=1.0)
    for k in ("leg_speed_cap", "path_track"):
        cfg.reward_config.scales[k] = 0.0
    apply = {"v1": None, "v2": apply_v2, "v3": apply_v3, "v4a": apply_v4a, "v4b": apply_v4b, "v4c": apply_v4c,
             "v7a": apply_v7a, "v7b": apply_v7b, "v7c": apply_v7c}
    if variant not in apply:
        raise ValueError(f"unknown variant {variant!r}")
    if apply[variant]:
        apply[variant](cfg)
    return cfg


def apply_v2(cfg):
    """Stage-1 v2 (DEV-tested before the held-out eval). Thresholds / held-out set unchanged."""
    cfg.v2 = dict(wrist_kp=20.0,                     # INC-0047 (confirmed): stock wrist kp 2.0 -> copy error
                  freeze_phase_at_zero_cmd=True,     # INC-0048 (a): no stepping clock while told to stand
                  phase_reward_command_only=True,    # INC-0048 (a): no drift -> stepping-reward feedback loop
                  zero_cmd_prob=0.25)                # INC-0048 (a): standing is 25 % of the commands, not 10 %
    cfg.reward_config.scales["stand_vel"] = -1.0     # INC-0048 (a): base speed while told to stand
    cfg.reward_config.tracking_sigma = 0.15          # INC-0048 (b): sharper velocity tracking (was 0.25)
    cfg.reward_config.scales["action_rate"] = -0.05  # INC-0050 (2): action chatter (Playground G1: 0.0)
    cfg.upper_body["mode_probs"] = [0.15, 0.45, 0.2, 0.2]   # INC-0050 (3): + mode 3 = symmetric two-arm goals
    cfg.reward_config.scales["tracking_ang_vel"] = 1.0   # INC-0048 (b): yaw tracking weight (was 0.75)
    return cfg


def apply_v4a(cfg):
    """v4a = v3 + (INC-0057) feet-distance cost against the foot-foot contact termination (humanoid-gym feet_distance
    idea; 0 at normal stance: 0.1st percentile of v3's DEV foot spacing is 0.15-0.17 m, the termination came at 0.10 m)
    + (INC-0058) the v3 heading reward un-saturated (sigma 0.1 -> 1.0: at the 0.5 rad clip it gave exp(-2.5) = 0.08,
    no gradient during in-place turns) + a hard wz tracking term exp(-k|e|) - lin|e| (humanoid-gym track_vel_hard,
    angular part), whose gradient does not vanish at small errors against a constant (L1-like) opposing cost."""
    apply_v3(cfg)
    cfg.v3["heading_sigma"] = 1.0
    cfg.reward_config.scales["feet_distance"] = -20.0
    cfg.reward_config.scales["tracking_ang_vel_hard"] = 0.5


def apply_v7a(cfg):
    """v7a = v4a + a BOUNDED leg speed-cap cost (stage-2 speed_caps 0.895 from the v4a leg chatter, INC-0066):
    mean over the 12 legs of 1 - exp(-excess / leg_speed_sigma), excess over the safety.yaml caps. In [0, 1], so at
    -2.0 x dt it costs at most 0.04 per step: staying alive always pays (INC-0065 / 0066)."""
    apply_v4a(cfg)
    cfg.reward_config.scales["leg_speed_cap"] = -2.0


def apply_v7b(cfg):
    """v7b = v7a + commanded-PATH tracking (stage-2 root_drift: the reference path integrates the commanded velocity
    along the commanded yaw, so turn under-shoot and xy error both add up): exp(-|p - p_ref|^2 / path_sigma^2)."""
    apply_v7a(cfg)
    cfg.reward_config.scales["path_track"] = 0.5


def apply_v7c(cfg):
    """v7c = v7b with the leg speed-cap weight doubled (p021M kept speed_caps 0.895 under a bounded weight of 1)."""
    apply_v7b(cfg)
    cfg.reward_config.scales["leg_speed_cap"] = -4.0


def leg_speed_excess(a, last_a, scale, dt, caps):
    """Per-leg-joint target speed over its cap (rad/s, >= 0); target = default + scale * a (Playground)."""
    return jp.maximum(0.0, scale * jp.abs(a - last_a) / dt - caps)


def path_update(ref, yaw_ref, pos, yaw, cmd, new_cmd, dt, clip):
    """Commanded path: on a new command restart at the robot (pos, its yaw); else integrate the commanded yaw rate,
    then move along the commanded body velocity at the new yaw. |ref - pos| is clipped to `clip` (toward the robot)."""
    yaw_ref = jp.where(new_cmd, yaw, yaw_ref + dt * cmd[2])
    c, s = jp.cos(yaw_ref), jp.sin(yaw_ref)
    adv = dt * jp.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1]])
    ref = jp.where(new_cmd, pos, ref + adv)
    d = ref - pos
    n = jp.linalg.norm(d)
    ref = pos + d * jp.minimum(1.0, clip / jp.maximum(n, 1e-9))
    return ref, yaw_ref


def apply_v4b(cfg):
    """v4b = v4a + (INC-0058) Playground's L1 hip roll / yaw deviation cost (-0.25, constant gradient -> constant
    under-turn offset) replaced by a squared one (unitree_rl_gym G1 hip_pos, -1.0)."""
    apply_v4a(cfg)
    cfg.reward_config.scales["joint_deviation_hip"] = 0.0
    cfg.reward_config.scales["hip_pos_sq"] = -1.0


def apply_v4c(cfg):
    """v4c = v4b + (INC-0059) yaw-rate-change cost x10 (v3's was 1-3 % of the tracking terms) + (INC-0060) a real
    foot-slip cost: squared foot velocity while in contact (unitree_rl_gym contact_no_vel, -0.2; Playground's feet_slip
    penalises the PELVIS speed) + the stand anchor x3."""
    apply_v4b(cfg)
    s = cfg.reward_config.scales
    s["yaw_rate_change"] = 10 * s["yaw_rate_change"]
    s["foot_contact_vel"] = -0.2
    s["stand_anchor"] = 3 * s["stand_anchor"]


def apply_v3(cfg):
    """Stage-1 v3 = v2 + fixes for the causes measured on v2 (DEV + scripts/rl_diag_stage1.py, 2026-11-30):
    INC-0052 turn: a STEADY under-turn (achieved ~= command - 0.25..0.3 rad/s; 2/3 of the turn MSE is bias) that the
      turn costs do not explain (they rise ~0.1 for a ~0.3 tracking gain): the instantaneous yaw-rate reward is
      flat (~0.5 for every command) because the gait wobble masks the bias -> a low-noise INTEGRATED heading-error
      reward, plus pure in-place turns (6.7 % of Playground's command box, the worst case) at 15 %; and the
      >3.2 Hz pelvis yaw wobble (0.21 rms even walking straight) -> a step-to-step yaw-rate change cost.
    INC-0053 stand: drift = stepping walk-off at ~0.08 m/s that a VELOCITY-only penalty barely sees -> a position
      anchor cost while told to stand; training never held an extreme upper-body pose > ~2 s (DEV holds 18 s) ->
      30 % of episodes with ~8 s holds."""
    apply_v2(cfg)
    cfg.v3.update(pure_turn_prob=0.15, long_hold_prob=0.3)
    cfg.reward_config.scales["tracking_heading"] = 0.5
    cfg.reward_config.scales["stand_anchor"] = -1.0
    cfg.reward_config.scales["yaw_rate_change"] = -0.5
    return cfg


class G1LegsJoystick(g1j.Joystick):
    def __init__(self, task: str = "flat_terrain", config=None, config_overrides=None, clip_bank: np.ndarray | None = None):
        mjx_env.ensure_menagerie_exists()     # G1 meshes (MuJoCo Menagerie, pinned commit); registry.load does this too
        super().__init__(task=task, config=config or default_config(), config_overrides=config_overrides)
        v2 = dict(self._config.v2) if "v2" in self._config else {}
        self._v2 = v2
        self._v3 = dict(self._config.v3) if "v3" in self._config else {}
        if v2.get("wrist_kp"):                # stronger wrist position gains (INC-0047), then rebuild the MJX model
            kp = float(v2["wrist_kp"])
            for i in range(self._mj_model.nu):
                jn = self._mj_model.joint(self._mj_model.actuator_trnid[i, 0]).name
                if "wrist" in jn:
                    self._mj_model.actuator_gainprm[i, 0] = kp
                    self._mj_model.actuator_biasprm[i, 1] = -kp
            self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
        names = [self._mj_model.joint(i).name for i in range(1, self._mj_model.njnt)]       # qpos[7:] order
        self._joint_names = names
        self._leg_idx = jp.array([names.index(n) for n in dist.LEGS])
        self.up_names = [n for n in dist.UPPER_BODY if n in names]
        self._up_idx = jp.array([names.index(n) for n in self.up_names])
        ours = expected_limits()
        lo_m, hi_m = self._mj_model.jnt_range[1:].T
        lo = np.array([max(lo_m[names.index(n)], ours[n][0]) for n in self.up_names])
        hi = np.array([min(hi_m[names.index(n)], ours[n][1]) for n in self.up_names])
        self._up_lo, self._up_hi = jp.array(lo), jp.array(hi)
        self._up_caps = jp.array([dist.speed_cap(n) for n in self.up_names])
        self._leg_caps = jp.array([dist.speed_cap(names[i]) for i in np.asarray(self._leg_idx)])
        self._v7 = dict(self._config.v7) if "v7" in self._config else dict(leg_speed_sigma=1.0, path_sigma=0.25,
                                                                             path_clip_m=1.0)
        self._up_default = jp.clip(self._default_pose[self._up_idx], self._up_lo, self._up_hi)
        ub = self._config.upper_body
        mp = list(ub["mode_probs"]) + [0.0] * (4 - len(ub["mode_probs"]))      # v1: 3 modes, v2: 4
        self._mode_p = jp.array(mp, dtype=jp.float32)
        # mode 3 (v2): both arms get MIRRORED goals (pitch / elbow / wrist pitch equal, roll / yaw / wrist roll+yaw
        # negated) - coordinated CoM-shifting moves (both arms up / forward) that independent goals rarely produce
        L = [i for i, n in enumerate(self.up_names) if n.startswith("left_")]
        self._mirror_src = np.arange(len(self.up_names))
        self._mirror_sign = np.ones(len(self.up_names))
        for i in L:
            rn = "right_" + self.up_names[i][len("left_"):]
            j = self.up_names.index(rn)
            self._mirror_src[j] = i
            if any(k in rn for k in ("roll", "yaw")):
                self._mirror_sign[j] = -1.0
        self._mirror_src, self._mirror_sign = jp.asarray(self._mirror_src), jp.asarray(self._mirror_sign)
        self._hold_s, self._speed_frac = ub["hold_s"], ub["speed_fraction"]
        self._external = bool(ub.get("external", False))
        if clip_bank is not None:
            bank = np.clip(np.asarray(clip_bank, np.float32), lo, hi)       # (K, T, n_up), already slowed + resampled
            self._bank = jp.array(bank)
        else:
            self._bank = None

    @property
    def action_size(self) -> int:
        return 12

    # ------------------------------------------------------------------ disturbance
    def _new_goals(self, rng):
        k1, k2 = jax.random.split(rng)
        goal = jax.random.uniform(k1, self._up_lo.shape, minval=self._up_lo, maxval=self._up_hi)
        speed = self._up_caps * jax.random.uniform(k2, self._up_caps.shape, minval=self._speed_frac[0],
                                                   maxval=self._speed_frac[1])
        return goal, speed

    def _ub_init(self, info, rng, qpos_joints):
        k1, k2, k3 = jax.random.split(rng, 3)
        mode = jax.random.choice(k1, 4, p=self._mode_p)
        if self._bank is None:
            mode = jp.where(mode == 2, 1, mode)
        goal, speed = self._new_goals(k2)
        info["ub_mode"] = mode
        info["ub_goal"], info["ub_speed"] = goal, speed
        info["ub_target"] = jp.clip(qpos_joints[self._up_idx], self._up_lo, self._up_hi)
        info["ub_clip"] = jax.random.randint(k3, (), 0, 1 if self._bank is None else self._bank.shape[0])
        info["ub_t"] = jp.zeros((), jp.int32)
        k4 = jax.random.fold_in(k3, 7)
        info["ub_long_hold"] = jax.random.bernoulli(k4, float(self._v3.get("long_hold_prob", 0.0)))
        return info

    def _ub_step(self, info, rng):
        k1, k2 = jax.random.split(rng)
        mean_hold = jp.where(info["ub_long_hold"], float(self._v3.get("long_hold_s", 8.0)),
                             (self._hold_s[0] + self._hold_s[1]) / 2)   # v3: some episodes hold poses for ~8 s
        p_resample = self.dt / mean_hold
        resample = jax.random.bernoulli(k1, p_resample, self._up_lo.shape)
        g_new, s_new = self._new_goals(k2)
        goal = jp.where(resample, g_new, info["ub_goal"])
        speed = jp.where(resample, s_new, info["ub_speed"])
        if self._bank is not None:
            t = jp.mod(info["ub_t"], self._bank.shape[1])
            clip_goal = self._bank[info["ub_clip"], t]
        else:
            clip_goal = goal
        mode = info["ub_mode"]
        mirrored = jp.clip(goal[self._mirror_src] * self._mirror_sign, self._up_lo, self._up_hi)
        g = jp.where(mode == 0, self._up_default, jp.where(mode == 1, goal, jp.where(mode == 2, clip_goal, mirrored)))
        s = jp.where(mode == 1, speed, jp.where(mode == 3, speed[self._mirror_src], self._up_caps))   # mode 3: equal arm speeds
        if "ub_speed_scale" in info:                      # S2 w3: per-episode arm speed scale (random / mirrored goals)
            s = s * jp.where((mode == 1) | (mode == 3), info["ub_speed_scale"], 1.0)
        info["ub_target"] = dist.step(jp, info["ub_target"], g, s, self.dt, self._up_lo, self._up_hi)
        info["ub_goal"], info["ub_speed"], info["ub_t"] = goal, speed, info["ub_t"] + 1
        return info

    # ------------------------------------------------------------------ env api
    def _base_reset(self, rng):
        """Playground's Joystick.reset (G1PlusWalk overrides it: its noise size is hard-coded to 29 joints)."""
        return g1j.Joystick.reset(self, rng)

    def reset(self, rng):
        rng, k_ub = jax.random.split(rng)
        state = self._base_reset(rng)
        info = dict(state.info)
        info["last_act"] = jp.zeros(12)
        info["last_last_act"] = jp.zeros(12)
        info = self._ub_init(info, k_ub, state.data.qpos[7:])
        info["heading_err"] = jp.zeros(())                               # v3 terms (computed always, scaled 0 before v3)
        info["stand_anchor"] = state.data.qpos[0:2]
        info["last_wz"] = self.get_gyro(state.data, "pelvis")[2]
        q0 = state.data.qpos
        info["path_ref"] = q0[0:2]                                         # v7 commanded path (scaled 0 before v7)
        info["path_yaw"] = 2 * jp.arctan2(q0[6], q0[3])
        contact = jp.array([state.data.sensordata[self._mj_model.sensor_adr[s]] > 0
                            for s in self._feet_floor_found_sensor])
        return state.replace(info=info, obs=self._get_obs(state.data, info, contact))

    def reset_from_rest(self, rng, from_rest=True):
        """reset() with ZERO initial base velocity (INC-0056: the nominal stand-drift check starts from rest; push /
        initial-velocity recovery belongs to the randomised checks). Same rng -> same pose, joints, clock, upper body.
        `from_rest` may be a traced bool (vmapped evals): False returns reset()'s state (obs / info unchanged)."""
        state = self.reset(rng)
        qv = state.data.qvel
        data = state.data.replace(qvel=jp.where(from_rest, qv.at[0:6].set(0.0), qv))
        data = mjx.forward(self.mjx_model, data)
        contact = jp.array([data.sensordata[self._mj_model.sensor_adr[s]] > 0 for s in self._feet_floor_found_sensor])
        info = dict(state.info)
        info["last_wz"] = self.get_gyro(data, "pelvis")[2]
        obs = self._get_obs(data, info, contact)
        pick = lambda new, old: jax.tree.map(lambda n, o: jp.where(from_rest, n, o), new, old)
        return state.replace(data=data, obs=pick(obs, state.obs), info=pick(info, dict(state.info)))

    def full_action(self, leg_action, ub_target):
        """29-dim action of the stock env: legs from the policy, upper body = the disturbance targets."""
        a = jp.zeros(self.mjx_model.nu)
        a = a.at[self._leg_idx].set(leg_action)
        return a.at[self._up_idx].set((ub_target - self._default_pose[self._up_idx]) / self._config.action_scale)

    def step(self, state, action):
        info = dict(state.info)
        info["rng"], k_ub = jax.random.split(info["rng"])
        if not self._external:
            info = self._ub_step(info, k_ub)
        prev = info["last_act"]
        cmd = info["command"]
        state = super().step(state.replace(info=info), self.full_action(action, info["ub_target"]))
        info = dict(state.info)
        wz = self.get_gyro(state.data, "pelvis")[2]
        clip = float(self._v3.get("heading_err_clip", 0.5))
        err = jp.clip(info["heading_err"] + (cmd[2] - wz) * self.dt, -clip, clip)    # integrated yaw error
        info["heading_err"] = jp.where(jp.any(info["command"] != cmd), 0.0, err)     # new command: start over
        still = jp.linalg.norm(cmd) < 0.01
        info["stand_anchor"] = jp.where(still, info["stand_anchor"], state.data.qpos[0:2])   # fixed while told to stand
        info["last_wz"] = wz
        q = state.data.qpos
        info["path_ref"], info["path_yaw"] = path_update(info["path_ref"], info["path_yaw"], q[0:2],
                                                         2 * jp.arctan2(q[6], q[3]), cmd, jp.any(info["command"] != cmd),
                                                         self.dt, float(self._v7["path_clip_m"]))
        info["last_last_act"], info["last_act"] = prev, action              # leg actions only
        if self._v2.get("freeze_phase_at_zero_cmd"):                       # Playground's own (commented) fix
            still = jp.linalg.norm(info["command"]) < 0.01
            info["phase"] = jp.where(still, jp.ones(2) * jp.pi, info["phase"])
        return state.replace(info=info)

    # ------------------------------------------------------------------ v2 reward / command changes
    def sample_command(self, rng):
        p0 = float(self._v2.get("zero_cmd_prob", 0.1)) if hasattr(self, "_v2") else 0.1
        pt = float(self._v3.get("pure_turn_prob", 0.0)) if hasattr(self, "_v3") else 0.0
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        cmd = super().sample_command(k1)                       # (has its own 10 % zero draw)
        p0 = p0 / (1.0 - pt)                                    # zeros stay p0 of ALL commands after the pure turns
        extra = jp.maximum(0.0, (p0 - 0.1) / 0.9)               # top up to p0 in total
        cmd = jp.where(jax.random.bernoulli(k2, extra), jp.zeros(3), cmd)
        if pt <= 0.0:
            return cmd
        lo, hi = self._config.ang_vel_yaw                       # v3: pure in-place turns (INC-0052)
        turn = jp.array([0.0, 0.0, 1.0]) * jax.random.uniform(k4, minval=lo, maxval=hi)
        return jp.where(jax.random.bernoulli(k3, pt), turn, cmd)

    def _reward_feet_phase(self, data, phase, foot_height, command):
        r = super()._reward_feet_phase(data, phase, foot_height, command)
        if self._v2.get("phase_reward_command_only"):
            return r * (jp.linalg.norm(command) > 0.01)        # no reward for stepping because of drift
        return r

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        r = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        still = jp.linalg.norm(info["command"]) < 0.01
        v = self.get_local_linvel(data, "pelvis")[:2]
        wz = self.get_gyro(data, "pelvis")[2]
        r["stand_vel"] = (jp.linalg.norm(v) + jp.abs(wz)) * still
        # v3 (scaled 0 before v3): integrated heading error, position anchor while standing, yaw-rate change
        r["tracking_heading"] = jp.exp(-jp.square(info["heading_err"]) / float(self._v3.get("heading_sigma", 0.1)))
        r["stand_anchor"] = jp.minimum(jp.linalg.norm(data.qpos[0:2] - info["stand_anchor"]),
                                       float(self._v3.get("anchor_clip_m", 1.0))) * still
        r["yaw_rate_change"] = jp.square(wz - info["last_wz"])
        # v4 (scaled 0 before v4)
        v4 = self._config.v4
        feet = data.site_xpos[self._feet_site_id]
        r["feet_distance"] = jp.maximum(0.0, v4["feet_min_dist"] - jp.linalg.norm(feet[0, :2] - feet[1, :2]))
        e = jp.abs(info["command"][2] - wz)
        r["tracking_ang_vel_hard"] = jp.exp(-v4["ang_hard_k"] * e) - v4["ang_hard_lin"] * e
        q = data.qpos[7:]
        r["hip_pos_sq"] = jp.sum(jp.square(q[self._hip_indices] - self._default_pose[self._hip_indices]))
        fv = data.sensordata[self._foot_linvel_sensor_adr].reshape(2, 3)
        r["foot_contact_vel"] = jp.sum(jp.sum(jp.square(fv), axis=-1) * contact)
        # v7 (scaled 0 before v7)
        a = action[self._leg_idx] if action.shape[-1] != 12 else action
        ex = leg_speed_excess(a, info["last_act"], self._config.action_scale, self.dt, self._leg_caps)
        r["leg_speed_cap"] = jp.mean(1.0 - jp.exp(-ex / float(self._v7["leg_speed_sigma"])))
        r["path_track"] = jp.exp(-jp.sum(jp.square(data.qpos[0:2] - info["path_ref"]))
                                 / float(self._v7["path_sigma"]) ** 2)
        if "walk_reward" in self._config:                 # humanoid2 S2 w2+ (INC-0079); absent in every older variant
            wr = self._config.walk_reward
            c = info["command"][:2]
            width = jp.maximum(float(wr["lin_width_k"]) * jp.linalg.norm(c), float(wr["lin_width_floor"]))
            r_lin = jp.exp(-jp.sum(jp.square(c - v)) / jp.square(width))   # statue under |cmd|: exp(-1/k^2)
            r["tracking_lin_vel"] = r_lin
            if wr["gate_yaw_by_lin"]:                     # yaw / heading pay only while the move command is tracked
                g = jp.where(still, 1.0, r_lin)
                for k in ("tracking_ang_vel", "tracking_heading", "tracking_ang_vel_hard"):
                    r[k] = r[k] * g
        return r

    # ------------------------------------------------------------------ leg-only regularisers
    def _cost_pose(self, qpos):
        return jp.sum(jp.square(qpos[self._leg_idx] - self._default_pose[self._leg_idx]))

    def _cost_stand_still(self, commands, qpos):
        cost = jp.sum(jp.abs(qpos[self._leg_idx] - self._default_pose[self._leg_idx]))
        return cost * (jp.linalg.norm(commands) < 0.01)

    def _cost_action_rate(self, act, last_act, last_last_act):
        del last_last_act
        if act.shape[-1] != last_act.shape[-1]:
            act = act[self._leg_idx]
        return jp.sum(jp.square(act - last_act))
