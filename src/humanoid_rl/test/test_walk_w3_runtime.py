"""S2 run-4 (w3) runtime side, written and committed BEFORE the code (fails on the run-3 code). No jax needed.
  * the CPU gate / DEV adapter (s0_eval.V4aAdapter) builds input 90 = integrated heading error with the training env's
    timing when the defaults file says heading_obs (walk_defaults_w3.json); the call-k obs holds the value after step
    k-2's update (as the env's obs returned by step k-1); update = clip(h + (cmd wz - gyro z) dt, +-0.5), then 0 if the
    command changes;
  * warm-start surgery run 3 (w2: 90 / 209 inputs) -> w3 (91 / 210): one ZERO first-layer row inserted at input 90 of
    both nets (policy and value: the heading sits right after the 90 state inputs), normaliser mean 0 / std 1 there;
  * DEV selection uses the variant's defaults file (walk_select --defaults; cloud_run_walk.sh passes it by variant)
    and the box can apply the w2 -> w3 surgery (--init-surgery)."""
import json
from pathlib import Path

import numpy as np

from humanoid_rl.unitree import s0_eval as S

ROOT = Path(__file__).resolve().parents[3]
D1 = ROOT / "src/humanoid_rl/config/walk_defaults_w1.json"
D3 = ROOT / "src/humanoid_rl/config/walk_defaults_w3.json"


class _Rob:
    def __init__(self, g):
        self.g = g

    def imu(self, data):
        return np.zeros(3), np.array([0.0, 0.0, self.g]), np.array([0.0, 0.0, -1.0])

    def q(self, data, names):
        return np.zeros(len(names))

    def qd(self, data, names):
        return np.zeros(len(names))


def _adapter(tmp_path, n_in, defaults):
    rng = np.random.default_rng(0)
    pol = dict(activation="swish", output="tanh", weights=[rng.normal(0, 0.5, (n_in, 16)).tolist(),
                                                           rng.normal(0, 0.5, (16, 12)).tolist()],
               biases=[np.zeros(16).tolist(), np.zeros(12).tolist()], obs_mean=np.zeros(n_in).tolist(),
               obs_std=np.ones(n_in).tolist(), meta={})
    p = tmp_path / "policy.json"
    p.write_text(json.dumps(pol))
    return S.V4aAdapter(p, defaults)


def test_defaults_w3_file():
    d1, d3 = json.loads(D1.read_text()), json.loads(D3.read_text())
    assert d3["heading_obs"] is True and d3["base_variant"] == "w3"
    assert d3["joints"] == d1["joints"] and np.allclose(d3["default_pose"], d1["default_pose"])
    assert not d1.get("heading_obs", False)


def test_adapter_heading_input_has_the_envs_timing(tmp_path):
    ad = _adapter(tmp_path, 91, D3)
    g, dt = 0.1, S.up.CTRL_DT
    rob = _Rob(g)
    A, B = np.array([0.3, 0.0, 0.0]), np.array([0.3, 0.0, 0.2])
    ad.reset(rob, None)                                   # call 0 (cmd 0)
    cmds = [A, A, A, B, B, B, B]                          # calls 1..7
    got = []
    for k, c in enumerate(cmds, start=1):
        _, o = ad.act(rob, None, c, k * dt)
        assert o.shape == (91,)
        got.append(o[90])
    # step j uses the command of call j; call k sees h after step k-2's update.
    # steps 0 (cmd 0), 1..3 (A): h -= g dt each; step 0 -> 1 is a command change (0 -> A): h = 0 after step 0;
    # step 3 -> 4 (A -> B): h = 0 after step 3; step 4..: h += (0.2 - g) dt
    h = 0.0
    seq = [np.zeros(3)] + cmds
    hist = []
    for j in range(len(seq) - 1):
        h = float(np.clip(h + (seq[j][2] - g) * dt, -0.5, 0.5))
        if np.any(seq[j + 1] != seq[j]):
            h = 0.0
        hist.append(h)
    want = [0.0] + hist[:len(cmds) - 1]                  # call 1 sees the reset value; call k sees hist[k-2]
    assert np.allclose(got, want, atol=1e-12), (got, want)
    assert any(abs(x) > 1e-6 for x in want)


def test_adapter_heading_clips(tmp_path):
    ad = _adapter(tmp_path, 91, D3)
    rob = _Rob(3.0)
    ad.reset(rob, None)
    o = None
    for k in range(1, 30):
        _, o = ad.act(rob, None, np.array([0.3, 0.0, 0.0]), k * 0.02)
    assert abs(o[90] + 0.5) < 1e-12


def test_adapter_without_heading_unchanged(tmp_path):
    ad = _adapter(tmp_path, 90, D1)
    ad.reset(_Rob(0.1), None)
    _, o = ad.act(_Rob(0.1), None, np.array([0.3, 0.0, 0.0]), 0.02)
    assert o.shape == (90,)


def test_surgery_w2_to_w3_inserts_one_zero_row_at_90():
    from humanoid_rl.train.warmstart_g1plus import w2_to_w3
    rng = np.random.default_rng(0)
    pol = {"params": {"hidden_0": {"kernel": rng.normal(size=(90, 8)), "bias": np.zeros(8)},
                      "hidden_1": {"kernel": rng.normal(size=(8, 24)), "bias": np.zeros(24)}}}
    val = {"params": {"hidden_0": {"kernel": rng.normal(size=(209, 8)), "bias": np.zeros(8)},
                      "hidden_1": {"kernel": rng.normal(size=(8, 1)), "bias": np.zeros(1)}}}
    mean = {"state": rng.normal(size=90), "privileged_state": rng.normal(size=209)}
    std = {"state": rng.uniform(0.5, 2, 90), "privileged_state": rng.uniform(0.5, 2, 209)}
    sv = {"state": rng.uniform(1, 9, 90), "privileged_state": rng.uniform(1, 9, 209)}
    p2, v2, m2, s2, sv2 = w2_to_w3(pol, val, mean, std, sv, 1000.0)
    for net, old, n in ((p2, pol, 91), (v2, val, 210)):
        k2, k = net["params"]["hidden_0"]["kernel"], old["params"]["hidden_0"]["kernel"]
        assert k2.shape == (n, 8) and np.all(k2[90] == 0) and np.all(k2[:90] == k[:90]) and np.all(k2[91:] == k[90:])
        assert np.all(net["params"]["hidden_1"]["kernel"] == old["params"]["hidden_1"]["kernel"])
    for key, n in (("state", 91), ("privileged_state", 210)):
        assert m2[key].shape == (n,) and m2[key][90] == 0 and s2[key][90] == 1 and sv2[key][90] == 1000.0
        assert np.all(m2[key][:90] == mean[key][:90]) and np.all(m2[key][91:] == mean[key][90:])
        assert np.all(s2[key][91:] == std[key][90:]) and np.all(sv2[key][91:] == sv[key][90:])
    # same output for heading 0: x_new = insert(x, 90, 0) -> identical first-layer pre-activations
    x = rng.normal(size=209)
    xn = np.insert(x, 90, 0.0)
    assert np.allclose(xn @ v2["params"]["hidden_0"]["kernel"], x @ val["params"]["hidden_0"]["kernel"])


def test_walk_select_passes_the_defaults_file():
    import importlib.util
    spec = importlib.util.spec_from_file_location("walk_select", ROOT / "scripts/walk_select.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cmd = m.gate_cmd(Path("/x/policy.json"), Path("/x/dev.json"), jobs=4, limit=None, defaults=D3)
    i = cmd.index("--defaults")
    assert cmd[i + 1] == str(D3)


def test_cloud_run_walk_wires_defaults_and_surgery():
    sh = (ROOT / "scripts/cloud_run_walk.sh").read_text()
    assert "--init-surgery)" in sh                                     # parsed option
    assert 'walk_defaults_${VARIANT}.json' in sh or "walk_defaults_$VARIANT.json" in sh
    assert "--defaults" in sh
