"""S2 (humanoid2): velocity-tracking WALKING policy on the G1+ walk model (humanoid_rl.walkmodel), legs-only action,
upper body (waist, arms, NECK) moved by the disturbance generator, Playground G1 joystick rewards (stage-1 v4a terms +
v7a bounded leg speed-cap cost with the rl_walk_policy_legs caps = G1+ URDF actuator limits, INC-0074).

Variant w2 = w1 + (INC-0079) command-scaled lin tracking width and yaw/heading gated by lin tracking under a move
command (a statue earned 91-98 % of a walker's return under w1). Variant w1:
  * model: G1+ walk model (31 DoF, URDF masses / efforts, safety-tightened ranges); obs = Playground state with 31
    joints (90 numbers); action = 12 leg targets, default + 0.5 a;
  * commands: walking only, inside the safety.yaml walk caps with margin: vx U(-0.45, 0.45), vy U(-0.3, 0.3), wz = 0
    (humanoid2 v1 does not turn; the yaw terms then reward holding the heading). Each axis nonzero with p 0.6
    (Playground G1 kept vy only 25 % of the time: v4a hardly side-steps, 2026-12-05 diagnostics), zero command 25 %;
  * phase clock: frozen at [pi, pi] while told to stand (v2+), RESTARTED at [0, pi] (feet anti-phase) on the first
    step with a walk command (v4a kept walking with both feet in phase after a stand);
  * domain randomisation (domain_randomize_g1plus): Playground's G1 ranges with the joint count / torso id taken from the
    model, plus leg kp U(0.9, 1.1) (the gate's eval range); pushes on (Playground: every 5-10 s, 0.1-2.0 m/s).
Playground code adapted here (reset, domain_randomize) is Apache-2.0 (Google DeepMind), marked below."""
from __future__ import annotations

import tempfile
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import math
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.g1 import joystick as g1j

from humanoid_common.joints import LEG_JOINTS

from .g1_legs_env import G1LegsJoystick, apply_v7a, default_config as legs_default_config

VARIANTS_W = ("w1", "w2", "w3")
S2_TRAIN_VARIANT = "w3"          # the variant the next S2 retrain uses (judged by test_s2_reward_audit.py)
_XML_CACHE = Path(tempfile.gettempdir()) / "humanoid2_g1plus_walk.xml"


def default_config(variant: str = "w1"):
    if variant not in VARIANTS_W:
        raise ValueError(f"unknown walk variant {variant!r}")
    cfg = legs_default_config("v4a")
    apply_v7a(cfg)                                           # bounded leg speed-cap cost (caps replaced below)
    cfg.lin_vel_x, cfg.lin_vel_y, cfg.ang_vel_yaw = [-0.45, 0.45], [-0.3, 0.3], [0.0, 0.0]
    cfg.command_config.b = [0.6, 0.6, 0.0]                  # P(axis kept); wz always 0
    cfg.v2["zero_cmd_prob"] = 0.25
    cfg.v3["pure_turn_prob"] = 0.0
    cfg.njmax = 31 * 2 + 8 * 4                               # Playground: 29 * 2 + 8 * 4 (contacts of the 31-DoF model)
    cfg.walk = dict(variant=variant, phase_restart_on_walk=True, leg_kp_scale=[0.9, 1.1])
    if variant in ("w2", "w3"):   # INC-0079: no reward for a statue under a move command
        # lin tracking width = max(k |v_cmd|, floor): a statue earns exp(-1/k^2) = exp(-4) for every |cmd| >= floor/k;
        # yaw / heading terms are multiplied by the lin tracking reward while a move command is given
        cfg.walk_reward = dict(lin_width_k=0.5, lin_width_floor=0.05, gate_yaw_by_lin=True)
    if variant == "w3":       # S2 run 4 (INC-0082 / INC-0083; test_walk_w3.py): reward = w2
        cfg.walk.update(heading_obs=True,             # state input 90 = integrated heading error (policy saw only wz)
                        action_latency_p=0.5,         # per episode: physics gets the previous leg action (DEV [0, 1])
                        ub_resample_on_reset=True,    # arm mode / goals / speed scale / latency re-drawn every episode
                        ub_speed_scales=[0.5, 1.0])   # per-episode arm speed scale (still arms = mode 0)
    return cfg


def with_curriculum(cfg, num_envs: int, ramp_steps: float = 30e6, start_steps: float = 0.0,
                    reset_noise_start: float = 0.2, base_vel_start: float = 0.2):
    """S2 run 2 difficulty curriculum (flag rl_walk_curriculum / rl_train_stage1 --curriculum; OFF by default).
    Level c = clip((start_steps + env steps so far x num_envs) / ramp_steps, 0, 1), per env (= global training steps:
    every env takes one step per global num_envs steps). At level c:
      * arm disturbance: actuator targets = default + c x (generator target - default) (c = 0: arms at the default pose);
      * pushes: each scheduled push fires with probability c (same magnitudes as the full task);
      * reset noise (re-drawn at every episode start, not only the cached first state): joint scale half-width
        0.5 x (r0 + (1 - r0) c), base velocity half-width 0.5 x (v0 + (1 - v0) c), r0 = reset_noise_start, v0 = base_vel_start.
    c = 1 (after ramp_steps) = the full w1/w2 task, with the reset noise re-drawn per episode. start_steps: a resumed run
    continues its level. Training env only; eval / gate envs are built without it (full difficulty)."""
    cfg.curriculum = dict(num_envs=int(num_envs), ramp_steps=float(ramp_steps), start_steps=float(start_steps),
                          reset_noise_start=float(reset_noise_start), base_vel_start=float(base_vel_start))
    return cfg


def curriculum_level(cur_k, cur: dict):
    """c for an env that has taken cur_k steps in this session (numpy or jax scalar)."""
    num = cur["start_steps"] + cur_k * cur["num_envs"]
    return jp.clip(num / cur["ramp_steps"], 0.0, 1.0)


def model_xml() -> Path:
    from humanoid_rl.walkmodel import build_spec
    spec, _ = build_spec()
    _XML_CACHE.write_text(spec.to_xml())
    return _XML_CACHE


def rl_walk_leg_caps() -> np.ndarray:
    from humanoid_safety.config import load_safety_config
    c = load_safety_config().rl_walk_leg_caps
    return np.array([c[n] for n in LEG_JOINTS])


class G1PlusWalk(G1LegsJoystick):
    def __init__(self, config=None, config_overrides=None):
        config = config or default_config()
        xml = model_xml()
        orig = g1j.consts.task_to_xml
        g1j.consts.task_to_xml = lambda task: xml           # Playground reads the scene XML from this path
        try:
            super().__init__(task="flat_terrain", config=config, config_overrides=config_overrides)
        finally:
            g1j.consts.task_to_xml = orig
        names = self._joint_names
        if [names[i] for i in np.asarray(self._leg_idx)] != list(LEG_JOINTS) or len(names) != 31:
            raise RuntimeError(f"unexpected joint layout {names}")
        self._leg_caps = jp.array(rl_walk_leg_caps())       # v7a cost against the rl_walk_policy_legs caps
        self._walk = dict(self._config.walk)
        self._cur = dict(self._config.curriculum) if "curriculum" in self._config else None

    # Adapted from mujoco_playground g1 Joystick.reset (Apache-2.0): joint-noise size from the model, not 29.
    def _base_reset(self, rng):
        qpos = self._init_q
        qvel = jp.zeros(self.mjx_model.nv)
        rng, key = jax.random.split(rng)
        qpos = qpos.at[0:2].set(qpos[0:2] + jax.random.uniform(key, (2,), minval=-0.5, maxval=0.5))
        rng, key = jax.random.split(rng)
        yaw = jax.random.uniform(key, (1,), minval=-3.14, maxval=3.14)
        qpos = qpos.at[3:7].set(math.quat_mul(qpos[3:7], math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)))
        rng, key = jax.random.split(rng)
        qpos = qpos.at[7:].set(qpos[7:] * jax.random.uniform(key, (self.mjx_model.nq - 7,), minval=0.5, maxval=1.5))
        rng, key = jax.random.split(rng)
        qvel = qvel.at[0:6].set(jax.random.uniform(key, (6,), minval=-0.5, maxval=0.5))
        data = mjx_env.make_data(self.mj_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:], impl=self.mjx_model.impl.value,
                                 naconmax=self._config.naconmax, njmax=self._config.njmax)
        data = mjx.forward(self.mjx_model, data)
        rng, key = jax.random.split(rng)
        gait_freq = jax.random.uniform(key, (1,), minval=1.25, maxval=1.5)
        rng, cmd_rng = jax.random.split(rng)
        cmd = self.sample_command(cmd_rng)
        rng, push_rng = jax.random.split(rng)
        pi = jax.random.uniform(push_rng, minval=self._config.push_config.interval_range[0],
                                maxval=self._config.push_config.interval_range[1])
        nu = self.mjx_model.nu
        info = {"rng": rng, "step": 0, "command": cmd, "last_act": jp.zeros(nu), "last_last_act": jp.zeros(nu),
                "motor_targets": jp.zeros(nu), "feet_air_time": jp.zeros(2), "last_contact": jp.zeros(2, dtype=bool),
                "swing_peak": jp.zeros(2), "phase_dt": 2 * jp.pi * self.dt * gait_freq, "phase": jp.array([0, jp.pi]),
                "push": jp.array([0.0, 0.0]), "push_step": 0,
                "push_interval_steps": jp.round(pi / self.dt).astype(jp.int32)}
        metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.reward_config.scales.keys()}
        metrics["swing_peak"] = jp.zeros(())
        contact = jp.array([data.sensordata[self._mj_model.sensor_adr[s]] > 0 for s in self._feet_floor_found_sensor])
        obs = self._get_obs(data, info, contact)
        reward, done = jp.zeros(2)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    # ------------------------------------------------------------------ curriculum (only when configured)
    def _episode_draws(self, info, rng):
        """w3 per-episode draws: latency flag, arm speed scale, the previous (applied) leg action. w1 / w2: none."""
        k1, k2 = jax.random.split(rng)
        if "action_latency_p" in self._walk:
            info["latency"] = jax.random.bernoulli(k1, float(self._walk["action_latency_p"])).astype(jp.int32)
            info["act_prev"] = jp.zeros(12)
        if "ub_speed_scales" in self._walk:
            sc = jp.asarray(self._walk["ub_speed_scales"], jp.float32)
            info["ub_speed_scale"] = sc[jax.random.randint(k2, (), 0, sc.shape[0])]
        return info

    def _new_episode(self, state):
        """w3 ub_resample_on_reset: Playground's Brax autoreset restores data / obs but keeps info, so the arm
        disturbance drawn at the first reset would stay for the whole training. At the first step of every episode
        (EpisodeWrapper's info['steps'] == 0; absent outside the training wrapper) re-draw it from the reset pose."""
        info = dict(state.info)
        info["rng"], k_ub, k_ep = jax.random.split(info["rng"], 3)
        fresh = self._episode_draws(self._ub_init(dict(info), k_ub, state.data.qpos[7:]), k_ep)
        if self._cur is not None:
            fresh["ub_raw"] = fresh["ub_target"]
        new = info["steps"] == 0
        keys = ("ub_mode", "ub_goal", "ub_speed", "ub_target", "ub_clip", "ub_t", "ub_long_hold", "latency", "act_prev",
                "ub_speed_scale", "ub_raw")
        for k in keys:
            if k in info:
                info[k] = jp.where(new, fresh[k], info[k])
        return state.replace(info=info)

    def _get_obs(self, data, info, contact):
        obs = super()._get_obs(data, info, contact)
        if not getattr(self, "_walk", {}).get("heading_obs"):
            return obs
        h = jp.reshape(jp.asarray(info.get("heading_err", 0.0), jp.float32), (1,))
        st = jp.concatenate([obs["state"], h])
        n = obs["state"].shape[0]
        return {"state": st, "privileged_state": jp.concatenate([st, obs["privileged_state"][n:]])}

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        if "leg_own" in info:            # w3 latency: costs on the policy's OWN leg action, not the delayed one applied
            action = action.at[self._leg_idx].set(info["leg_own"])
        return super()._get_reward(data, action, info, metrics, done, first_contact, contact)

    def reset(self, rng):
        state = super().reset(rng)
        if self._walk.get("action_latency_p") is not None or "ub_speed_scales" in self._walk:
            info = self._episode_draws(dict(state.info), jax.random.fold_in(rng, 77))
            state = state.replace(info=info)
        if self._cur is None:
            return state
        info = dict(state.info)
        info["cur_k"], info["cur_c"], info["ep_k"] = jp.zeros(()), curriculum_level(0.0, self._cur), jp.zeros((), jp.int32)
        info["ub_raw"] = info["ub_target"]
        return state.replace(info=info)

    def _ub_step(self, info, rng):
        if self._cur is None:
            return super()._ub_step(info, rng)
        info["ub_target"] = info["ub_raw"]                  # the generator runs on its own (unscaled) state
        info = super()._ub_step(info, rng)
        info["ub_raw"] = info["ub_target"]
        info["ub_target"] = self._up_default + info["cur_c"] * (info["ub_raw"] - self._up_default)
        return info

    def _curriculum_pre(self, state):
        info = dict(state.info)
        c = curriculum_level(info["cur_k"], self._cur)
        info["cur_c"] = c
        info["rng"], k_q, k_v, k_p = jax.random.split(info["rng"], 4)
        first = info["ep_k"] == 0                            # the wrapper just restored the cached first state
        h_q = 0.5 * (self._cur["reset_noise_start"] + (1.0 - self._cur["reset_noise_start"]) * c)
        h_v = 0.5 * (self._cur["base_vel_start"] + (1.0 - self._cur["base_vel_start"]) * c)
        nj = self.mjx_model.nq - 7
        q = state.data.qpos.at[7:].set(self._init_q[7:] * jax.random.uniform(k_q, (nj,), minval=1 - h_q, maxval=1 + h_q))
        v = state.data.qvel.at[0:6].set(jax.random.uniform(k_v, (6,), minval=-h_v, maxval=h_v))
        data = state.data.replace(qpos=jp.where(first, q, state.data.qpos), qvel=jp.where(first, v, state.data.qvel))
        fire = jp.mod(info["push_step"] + 1, info["push_interval_steps"]) == 0
        skip = fire & ~jax.random.bernoulli(k_p, c)          # a skipped push: shift the schedule by one step
        info["push_step"] = info["push_step"] + skip.astype(jp.asarray(info["push_step"]).dtype)
        return state.replace(data=data, info=info)

    def step(self, state, action):
        if self._walk.get("ub_resample_on_reset") and "steps" in state.info:
            state = self._new_episode(state)
        prev_still = jp.linalg.norm(state.info["command"]) < 0.01
        if self._cur is not None:
            state = self._curriculum_pre(state)
        own = action
        if "latency" in state.info:      # w3: this episode's physics runs one control step behind the policy
            info = dict(state.info)
            action = jp.where(info["latency"] > 0, info["act_prev"], own)
            info["act_prev"], info["leg_own"] = own, own
            state = state.replace(info=info)
        state = super().step(state, action)
        if "latency" in state.info:
            info = dict(state.info)
            info["last_act"] = own           # the obs carries the policy's own output (CPU evaluator / live)
            info.pop("leg_own")
            state = state.replace(info=info)
        if self._cur is not None:
            info = dict(state.info)
            info["ep_k"] = jp.where(state.done > 0, 0, info["ep_k"] + 1)
            info["cur_k"] = info["cur_k"] + 1.0
            state = state.replace(info=info)
        if self._walk.get("phase_restart_on_walk"):
            moving = jp.linalg.norm(state.info["command"]) >= 0.01
            info = dict(state.info)
            info["phase"] = jp.where(prev_still & moving, jp.array([0.0, jp.pi]), info["phase"])
            state = state.replace(info=info)
        return state


# Adapted from mujoco_playground g1 randomize.domain_randomize (Apache-2.0): dof count and torso id from the model,
# plus leg actuator kp scaling (the S0/S2 gate's eval range).
def domain_randomize_g1plus(model, rng, mj_model=None, leg_actuators=tuple(range(12)), kp_range=(0.9, 1.1)):
    nd = model.nv - 6
    torso = mj_model.body("torso_link").id if mj_model is not None else 16
    legs = jp.array(leg_actuators)

    @jax.vmap
    def rand(rng):
        rng, k = jax.random.split(rng)
        f = jax.random.uniform(k, minval=0.4, maxval=1.0)
        pair_friction = model.pair_friction.at[0:2, 0:2].set(f)
        rng, k = jax.random.split(rng)
        fl = model.dof_frictionloss.at[6:].set(model.dof_frictionloss[6:] * jax.random.uniform(k, (nd,), minval=0.5, maxval=2.0))
        rng, k = jax.random.split(rng)
        arm = model.dof_armature.at[6:].set(model.dof_armature[6:] * jax.random.uniform(k, (nd,), minval=1.0, maxval=1.05))
        rng, k = jax.random.split(rng)
        mass = model.body_mass * jax.random.uniform(k, (model.nbody,), minval=0.9, maxval=1.1)
        rng, k = jax.random.split(rng)
        mass = mass.at[torso].add(jax.random.uniform(k, minval=-1.0, maxval=1.0))
        rng, k = jax.random.split(rng)
        q0 = model.qpos0.at[7:].add(jax.random.uniform(k, (model.nq - 7,), minval=-0.05, maxval=0.05))
        rng, k = jax.random.split(rng)
        s = jax.random.uniform(k, (len(leg_actuators),), minval=kp_range[0], maxval=kp_range[1])
        gain = model.actuator_gainprm.at[legs, 0].set(model.actuator_gainprm[legs, 0] * s)
        bias = model.actuator_biasprm.at[legs, 1].set(model.actuator_biasprm[legs, 1] * s)
        return pair_friction, fl, arm, mass, q0, gain, bias

    pf, fl, arm, mass, q0, gain, bias = rand(rng)
    keys = ("pair_friction", "dof_frictionloss", "dof_armature", "body_mass", "qpos0", "actuator_gainprm",
            "actuator_biasprm")
    in_axes = jax.tree_util.tree_map(lambda x: None, model).tree_replace({k: 0 for k in keys})
    model = model.tree_replace(dict(zip(keys, (pf, fl, arm, mass, q0, gain, bias))))
    return model, in_axes
