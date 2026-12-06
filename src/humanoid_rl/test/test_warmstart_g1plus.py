"""Warm start of the G1+ walk env from the stock-G1 v4a policy (S2 run 2): after surgery the G1+ nets must compute
EXACTLY the stock nets on the same robot state, whatever the neck values are."""
import os
from pathlib import Path

import numpy as np
import pytest

from humanoid_rl.train import warmstart_g1plus as W

ROOT = Path(__file__).resolve().parents[3]
V4A_CKPT = ROOT / "rl_runs/v4a/ckpt/000006389760"


def test_layout_sizes_match_playground():
    assert W.sizes(False, 29) == 86 and W.sizes(True, 29) == 199        # stock G1 (v4a checkpoint shapes)
    assert W.sizes(False, 31) == 90 and W.sizes(True, 31) == 209        # G1+ walk env (measured 2026-12-06)
    o2n, n = W.index_map(False)
    assert n == 90 and len(o2n) == 86 and len(set(o2n)) == 86
    assert sorted(set(range(90)) - set(o2n)) == [41, 42, 72, 73]          # the neck q, qd slots
    o2n, n = W.index_map(True)
    assert n == 209 and sorted(set(range(209)) - set(o2n)) == [41, 42, 72, 73, 134, 135, 165, 166, 197, 198]


def _mlp(rng, sizes):
    return {"params": {f"hidden_{i}": {"kernel": rng.normal(size=(a, b)).astype(np.float32),
                                       "bias": rng.normal(size=b).astype(np.float32)}
                       for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]))}}


def _fwd(p, x, mean, std):
    h = (x - mean) / std
    names = sorted(p["params"], key=lambda k: int(k.split("_")[-1]))
    for i, n in enumerate(names):
        h = h @ p["params"][n]["kernel"] + p["params"][n]["bias"]
        if i < len(names) - 1:
            h = h / (1 + np.exp(-h))
    return h


def test_surgery_reproduces_the_stock_nets_exactly():
    rng = np.random.default_rng(0)
    pol, val = _mlp(rng, [86, 64, 32, 24]), _mlp(rng, [199, 64, 32, 1])
    mean = {"state": rng.normal(size=86), "privileged_state": rng.normal(size=199)}
    std = {k: rng.uniform(0.5, 2, size=v.size) for k, v in mean.items()}
    sv = {k: std[k] ** 2 * 1000.0 for k in mean}
    p2, v2, m2, s2, sv2 = W.surgery(pol, val, mean, std, sv, 1000.0)
    for key, net_old, net_new, n_new in (("state", pol, p2, 90), ("privileged_state", val, v2, 209)):
        o2n, _ = W.index_map(key == "privileged_state")
        for _ in range(5):
            x_new = rng.normal(size=n_new) * 3                       # neck slots get arbitrary values
            x_old = x_new[o2n]
            a = _fwd(net_old, x_old, mean[key], std[key])
            b = _fwd(net_new, x_new, m2[key], s2[key])
            assert np.allclose(a, b, atol=1e-5), key
        extra = sorted(set(range(n_new)) - set(o2n))
        assert np.all(m2[key][extra] == 0) and np.all(s2[key][extra] == 1) and np.all(sv2[key][extra] == 1000.0)
    assert pol["params"]["hidden_0"]["kernel"].shape == (86, 64)    # inputs not modified in place


@pytest.mark.skipif(not V4A_CKPT.exists(), reason="needs rl_runs/v4a/ckpt/000006389760 (git-ignored)")
def test_real_v4a_checkpoint_layout_and_env_sizes():
    pytest.importorskip("brax")
    pytest.importorskip("mujoco_playground")
    if os.environ.get("HUMANOID_LOCK_TESTS") != "1":
        pytest.skip("builds the JAX envs (CPU): HUMANOID_LOCK_TESTS=1")
    import jax
    from brax.training import checkpoint

    from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config as legs_config
    from humanoid_rl.train.g1plus_walk_env import G1PlusWalk, default_config
    norm, pol, val = checkpoint.load(str(V4A_CKPT))
    assert np.shape(pol["params"]["hidden_0"]["kernel"])[0] == 86 and np.shape(val["params"]["hidden_0"]["kernel"])[0] == 199
    plus, stock = G1PlusWalk(config=default_config("w2")), G1LegsJoystick(config=legs_config("v4a"))
    s = plus.reset(jax.random.PRNGKey(0))
    assert s.obs["state"].shape == (90,) and s.obs["privileged_state"].shape == (209,)
    ja = [plus.mj_model.joint(i).name for i in range(1, plus.mj_model.njnt)]
    jb = [stock.mj_model.joint(i).name for i in range(1, stock.mj_model.njnt)]
    aa = [plus.mj_model.actuator(i).name for i in range(plus.mj_model.nu)]
    ab = [stock.mj_model.actuator(i).name for i in range(stock.mj_model.nu)]
    assert ja[:29] == jb and ja[29:] == ["neck_pitch_joint", "neck_yaw_joint"]
    assert aa[:29] == ab and len(aa) == 31
