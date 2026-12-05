"""Unitree G1 policy runtime (humanoid2 S0): obs layout, gravity, LSTM maths, gate scoring helpers. Host-only, no torch.
Weights are third_party (git-ignored); tests that need them are skipped when absent."""
import numpy as np
import pytest

from humanoid_rl.unitree import policy as up
from humanoid_rl.unitree import s0_eval as S


def test_obs_layout_and_phase():
    o = up.build_obs([1, 2, 3], [1, 0, 0, 0], [0.3, -0.2, 0.0], up.DEFAULT + 0.1, np.ones(12), np.arange(12), 0.2)
    assert o.shape == (47,)
    assert np.allclose(o[0:3], [0.25, 0.5, 0.75]) and np.allclose(o[3:6], [0, 0, -1])
    assert np.allclose(o[6:9], [0.6, -0.4, 0.0]) and np.allclose(o[9:21], 0.1) and np.allclose(o[21:33], 0.05)
    assert np.allclose(o[33:45], np.arange(12)) and np.allclose(o[45:47], [1.0, 0.0])   # t = 0.2 s = quarter period


def test_lstm_matches_reference_maths():
    rng = np.random.default_rng(0)
    p = up.UnitreeG1Policy.__new__(up.UnitreeG1Policy)
    H = 4
    p.w_ih, p.w_hh, p.b = rng.normal(size=(4 * H, 47)), rng.normal(size=(4 * H, H)), rng.normal(size=4 * H)
    p.a0_w, p.a0_b, p.a2_w, p.a2_b = rng.normal(size=(3, H)), rng.normal(size=3), rng.normal(size=(12, 3)), np.zeros(12)
    p.H = H
    p.reset()
    x = rng.normal(size=47)
    z = p.w_ih @ x + p.b
    sg = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    c = sg(z[:H]) * np.tanh(z[2 * H:3 * H])
    h = sg(z[3 * H:]) * np.tanh(c)
    a = p.a0_w @ h + p.a0_b
    want = p.a2_w @ np.where(a > 0, a, np.exp(a) - 1)
    assert np.allclose(p(x), want)
    assert np.allclose(p.c, c)                       # state carried to the next call


def test_schedule_and_cases():
    H, _ = S.load_sets()
    assert np.allclose(S.schedule(H["velocity"]["forward"], 5.0), [0.3, 0, 0])
    assert np.allclose(S.schedule(H["velocity"]["forward"], 12.0), [0, 0, 0])
    cs = S.cases(H)
    assert len(cs) == 5 * 10 + 5 * 5 * 5 + 2 * 5 * 10
    assert all(3000 <= c[3] < 4000 and 3000 <= c[4] < 4000 for c in cs)


@pytest.mark.skipif(not up.NPZ.exists(), reason="run scripts/fetch_unitree_policy.sh")
def test_weights_load_and_policy_never_drives_upper_body():
    p = up.UnitreeG1Policy()
    assert p(np.zeros(47)).shape == (12,)
    r = S.Robot("g1plus")
    assert not set(r.leg_a) & set(r.up_a) and len(r.leg_a) == 12
