"""S2 run 2 curriculum (flag rl_walk_curriculum, default OFF): easy start (arms at default, no pushes, small reset noise)
ramping to the full task. CPU, the real G1PlusWalk env (JAX/MJX warp on CPU), a few minutes."""
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]


def test_flag_is_off_and_configs_have_no_curriculum_by_default():
    flags = yaml.safe_load((ROOT / "config/features.yaml").read_text())
    assert flags["rl_walk_curriculum"] is False
    pytest.importorskip("mujoco_playground")
    from humanoid_rl.train.g1plus_walk_env import default_config
    for v in ("w1", "w2"):
        assert "curriculum" not in default_config(v)


def _env(c_fixed, push_every_s=0.1):
    from humanoid_rl.train.g1plus_walk_env import G1PlusWalk, default_config, with_curriculum
    cfg = default_config("w2")
    cfg.push_config.enable = True
    cfg.push_config.interval_range = [push_every_s, push_every_s]
    ramp = 1e9
    with_curriculum(cfg, num_envs=1, ramp_steps=ramp, start_steps=c_fixed * ramp)   # c stays ~c_fixed for the test
    return G1PlusWalk(config=cfg)


def _run(env, T=150):
    import jax
    import jax.numpy as jp
    from mujoco_playground import wrapper
    w = wrapper.wrap_for_brax_training(env, episode_length=1000)
    st = w.reset(jax.random.split(jax.random.PRNGKey(0), 2))
    default = env._up_default

    def body(st, _):
        st = w.step(st, jp.zeros((2, 12)))                 # zero action: falls in ~1.3 s -> many episode restarts
        i = st.info
        return st, (i["cur_c"], jp.linalg.norm(i["push"], axis=-1), jp.abs(i["ub_target"] - default).max(-1),
                    i["ep_k"], st.done)
    _, out = jax.jit(lambda s: jax.lax.scan(body, s, None, length=T))(st)
    return [np.asarray(x) for x in out]


def test_level_zero_no_pushes_arms_at_default_small_reset_noise():
    pytest.importorskip("mujoco_playground")
    import jax
    env = _env(0.0)
    c, push, arm, ep_k, done = _run(env)
    assert np.all(c < 1e-6)
    assert np.all(push == 0), "a push fired at level 0"
    assert arm.max() < 1e-6, f"arm target left the default pose at level 0 ({arm.max():.3g} rad)"
    assert done.sum() >= 2 and np.all(ep_k[done > 0] == 0), "episodes must restart (ep_k = 0 after a done)"
    st = env.reset(jax.random.PRNGKey(3))
    q = np.asarray(env._curriculum_pre(st).data.qpos[7:])
    q0 = np.asarray(env._init_q[7:])
    assert np.all(np.abs(q - q0) <= 0.1 * np.abs(q0) + 1e-6), "reset noise above 0.5 x 0.2 at level 0"


def test_level_one_is_the_full_task():
    pytest.importorskip("mujoco_playground")
    import jax
    env = _env(1.0)
    c, push, arm, ep_k, done = _run(env)
    assert np.all(c > 1 - 1e-6)
    n_sched = 150 // 5 * 2
    assert (push > 0).sum() >= 0.8 * n_sched, f"only {(push > 0).sum()} of ~{n_sched} scheduled pushes fired at level 1"
    assert arm.max() > 0.05, "arm disturbance missing at level 1"
    devs = []
    for s in range(20):
        st = env.reset(jax.random.PRNGKey(s))
        q = np.asarray(env._curriculum_pre(st).data.qpos[7:])
        q0 = np.asarray(env._init_q[7:])
        nz = np.abs(q0) > 0.05
        devs.append(np.max(np.abs(q[nz] / q0[nz] - 1)))
    assert 0.3 < max(devs) <= 0.5 + 1e-6, f"level-1 reset noise should reach the full +-50 % ({max(devs):.2f})"


def test_level_ramps_linearly_with_global_steps():
    pytest.importorskip("mujoco_playground")
    from humanoid_rl.train.g1plus_walk_env import curriculum_level
    cur = dict(num_envs=8192, ramp_steps=30e6, start_steps=0.0)
    k = np.array([0, 30e6 / 8192 / 2, 30e6 / 8192, 1e5])
    assert np.allclose(np.asarray(curriculum_level(k, cur)), [0, 0.5, 1, 1])
    cur["start_steps"] = 15e6                                  # a resumed run continues its level
    assert np.isclose(float(curriculum_level(0.0, cur)), 0.5)
