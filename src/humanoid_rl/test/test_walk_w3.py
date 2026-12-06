"""S2 run-4 env changes (variant w3), each behind its own switch in cfg.walk and tested ALONE. Written and committed
BEFORE the changes (they fail on the run-3 code: no w3 variant / no such switches). CPU, the real env (JAX / MJX warp).
  heading_obs          : the integrated heading error the reward scores (info['heading_err']: sum of (cmd wz - gyro z)
                         dt, clipped +-0.5 rad, 0 after a command change) becomes state input 90 (state 91; privileged =
                         state 91 + the rest = 210), with the env's own obs lag (the obs returned by step j holds the
                         value after step j-1's update). Run-3 DEV heading drift 0.44 / 0.93 rad: the policy saw only
                         the yaw RATE.
  action_latency_p     : per EPISODE, with probability p, the physics gets the previous leg action (1 control step =
                         20 ms = DEV's action_latency_steps [0, 1]); info['last_act'] (obs) stays the policy's own
                         output, as in the CPU evaluator and live. CPU factor study (run 3, 60 episodes): latency alone
                         8/60 falls vs 1/60 without any randomisation; full DEV randomisation 10/60, latency 0 -> 7/60.
  ub_resample_on_reset : the arm disturbance (mode, goals, per-episode speed scale, long-hold flag, latency draw) is
                         re-drawn at EVERY episode start. Today the autoreset wrapper keeps info, so an env keeps its
                         first arm mode for the whole training (run-3 audit: 0 mode changes in 60 s, 13 % of envs never
                         move their arms). ub_speed_scales: per-episode arm speed scale (still = mode 0, slow, full).
Gate setup (s2_gate.gate_config): latency off and arm speed scale 1.0, like pushes / noise off, so the run-4 gate
measures what the run-3 gate measured."""
import numpy as np
import pytest

pytest.importorskip("mujoco_playground")


def _env(**walk):
    from humanoid_rl.train.g1plus_walk_env import G1PlusWalk, default_config
    cfg = default_config("w3")
    cfg.push_config.enable = False
    cfg.noise_config.level = 0.0
    cfg.walk.update(walk)
    return G1PlusWalk(config=cfg)


OFF = dict(heading_obs=False, action_latency_p=0.0, ub_resample_on_reset=False)


def test_w3_config_has_the_switches():
    from humanoid_rl.train.g1plus_walk_env import S2_TRAIN_VARIANT, VARIANTS_W, default_config
    assert "w3" in VARIANTS_W and S2_TRAIN_VARIANT == "w3"
    w = default_config("w3").walk
    assert w["heading_obs"] is True and w["action_latency_p"] == 0.5 and w["ub_resample_on_reset"] is True
    assert list(w["ub_speed_scales"]) == [0.5, 1.0]
    w2 = default_config("w2").walk
    for k in ("heading_obs", "action_latency_p", "ub_resample_on_reset", "ub_speed_scales"):
        assert k not in w2
    assert "walk_reward" in default_config("w3")           # w3 = w2 + the switches (reward unchanged)


def test_heading_obs_slot_and_timing():
    import jax
    env = _env(**{**OFF, "heading_obs": True})
    st = env.reset(jax.random.PRNGKey(0))
    assert st.obs["state"].shape == (91,) and st.obs["privileged_state"].shape == (210,)
    a = np.full(12, 0.3, np.float32)
    step = jax.jit(env.step)
    hist, obs = [float(st.info["heading_err"])], [float(st.obs["state"][90])]
    for _ in range(12):
        st = step(st, a)
        hist.append(float(st.info["heading_err"]))
        obs.append(float(st.obs["state"][90]))
    assert max(abs(h) for h in hist) > 1e-4, "heading error never moved: test is not sensitive"
    for k in range(1, len(obs)):
        assert abs(obs[k] - hist[k - 1]) < 1e-6, (k, obs[k], hist[k - 1])
    assert np.allclose(np.asarray(st.obs["privileged_state"][:91]), np.asarray(st.obs["state"]))


def test_heading_obs_off_keeps_the_w2_layout():
    import jax
    st = _env(**OFF).reset(jax.random.PRNGKey(0))
    assert st.obs["state"].shape == (90,) and st.obs["privileged_state"].shape == (209,)


def test_action_latency_delays_the_physics_not_the_observation():
    import jax
    acts = [np.full(12, v, np.float32) for v in (0.1, -0.2, 0.3, -0.1)]
    env = _env(**{**OFF, "action_latency_p": 1.0})                 # always delayed
    legs = np.asarray(env._leg_idx)
    d = np.asarray(env._default_pose)[legs]
    st = env.reset(jax.random.PRNGKey(1))
    step = jax.jit(env.step)
    for k, a in enumerate(acts):
        st = step(st, a)
        want = d + 0.5 * (acts[k - 1] if k >= 1 else np.zeros(12))
        assert np.allclose(np.asarray(st.info["motor_targets"])[legs], want, atol=1e-5), k
        assert np.allclose(np.asarray(st.info["last_act"]), a), "last_act must stay the policy's own output"
    env0 = _env(**OFF)                                              # never delayed
    st = jax.jit(env0.step)(env0.reset(jax.random.PRNGKey(1)), acts[0])
    assert np.allclose(np.asarray(st.info["motor_targets"])[legs], d + 0.5 * acts[0], atol=1e-5)


def test_action_latency_drawn_per_episode_with_probability_p():
    import jax
    env = _env(**{**OFF, "action_latency_p": 0.5})
    lat = np.asarray(jax.vmap(lambda k: env.reset(k).info["latency"])(jax.random.split(jax.random.PRNGKey(2), 400)))
    assert set(np.unique(lat)) <= {0, 1} and 0.4 < lat.mean() < 0.6


def test_arm_disturbance_and_latency_redrawn_at_every_episode_start():
    """Through Playground's Brax training wrapper (autoreset, info kept): 32 envs x 6 episodes of 5 steps."""
    import jax
    from mujoco_playground import wrapper
    env = _env(heading_obs=False, action_latency_p=0.5, ub_resample_on_reset=True, ub_speed_scales=[0.5, 1.0])
    w = wrapper.wrap_for_brax_training(env, episode_length=5)
    st = w.reset(jax.random.split(jax.random.PRNGKey(3), 32))
    step = jax.jit(w.step)
    a = np.zeros((32, 12), np.float32)
    up = np.asarray(env._up_idx)
    lo, hi, caps = (np.asarray(x) for x in (env._up_lo, env._up_hi, env._up_caps))
    modes, scales, lats = [], [], []
    for k in range(30):
        new_ep = np.asarray(st.info["steps"]) == 0
        q_reset = np.clip(np.asarray(st.data.qpos)[:, 7:][:, up], lo, hi)
        st = step(st, a)
        modes.append(np.asarray(st.info["ub_mode"]))
        scales.append(np.asarray(st.info["ub_speed_scale"]))
        lats.append(np.asarray(st.info["latency"]))
        if k > 0 and new_ep.any():           # first step of a new episode: arm targets start from the reset pose
            err = np.abs(np.asarray(st.info["ub_target"])[new_ep] - q_reset[new_ep])
            assert np.all(err <= caps * env.dt + 1e-5), err.max()
    modes, scales, lats = map(np.stack, (modes, scales, lats))
    assert set(np.unique(scales)) == {0.5, 1.0}
    changed = lambda x: np.mean([len(np.unique(x[:, e])) > 1 for e in range(x.shape[1])])
    assert changed(modes) > 0.7, changed(modes)          # P(same mode in 6 episodes) ~ 0.08 per env
    assert changed(scales) > 0.8 and changed(lats) > 0.8


def test_gate_setup_has_latency_off_and_full_arm_speed():
    from humanoid_rl.train.s2_gate import gate_config
    cfg = gate_config("w3")
    assert not cfg.push_config.enable and cfg.noise_config.level == 0.0
    assert cfg.walk["action_latency_p"] == 0.0 and list(cfg.walk["ub_speed_scales"]) == [1.0]
    assert cfg.walk["heading_obs"] is True
    assert "action_latency_p" not in gate_config("w2").walk
