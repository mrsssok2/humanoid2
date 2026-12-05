"""INC-0077: the CPU gate adapter (s0_eval.V4aAdapter, used for v4a and S2) must build the observation with the SAME
timing as the Playground joystick env it was trained in. Playground g1/joystick.py step(): the obs is built (line ~380)
BEFORE phase advances (~394) and BEFORE last_act <- action (~403); our legs env then sets last_act = the leg action.
Measured in the S2 env (MJX, exact 0.0000): obs[k].last_act == a[k-2], and obs[k] shows the phase of one step
earlier. The old adapter used a[k-1] and the current phase (one step ahead)."""
import json
from pathlib import Path

import numpy as np

from humanoid_rl.unitree import s0_eval as S

ROOT = Path(__file__).resolve().parents[3]
DEFAULTS = ROOT / "src/humanoid_rl/config/walk_defaults_w1.json"
LA, PH = slice(74, 86), slice(86, 90)


class _Rob:
    def imu(self, data):
        return np.zeros(3), np.zeros(3), np.array([0.0, 0.0, -1.0])

    def q(self, data, names):
        return np.zeros(len(names))

    def qd(self, data, names):
        return np.zeros(len(names))


def _adapter(tmp_path):
    rng = np.random.default_rng(0)
    pol = dict(activation="swish", output="tanh", weights=[rng.normal(0, 0.5, (90, 16)).tolist(),
                                                           rng.normal(0, 0.5, (16, 12)).tolist()],
               biases=[np.zeros(16).tolist(), np.zeros(12).tolist()], obs_mean=np.zeros(90).tolist(),
               obs_std=np.ones(90).tolist(), meta={})
    p = tmp_path / "policy.json"
    p.write_text(json.dumps(pol))
    return S.V4aAdapter(p, DEFAULTS)


def test_last_action_and_phase_have_the_envs_timing(tmp_path):
    ad = _adapter(tmp_path)
    rob, cmd = _Rob(), np.array([0.3, 0.0, 0.0])
    t0 = ad.reset(rob, None)
    acts = [(np.asarray(t0) - ad.default[:12]) / ad.scale]
    obs = []
    for k in range(1, 6):
        tgt, o = ad.act(rob, None, cmd, k * 0.02)
        obs.append(o)
        acts.append((np.asarray(tgt) - ad.default[:12]) / ad.scale)
    # obs from call k (k = 1..5; call 0 = reset) carries a[k-2]
    assert np.allclose(obs[0][LA], 0.0)                      # call 1: a[-1] = 0 (reset info)
    for k in range(2, 6):
        assert np.allclose(obs[k - 1][LA], acts[k - 2]), k
        assert not np.allclose(obs[k - 1][LA], acts[k - 1]), k
    # phase, as the env produces it for reset (cmd 0) then a walk command: reset phase [0, pi]; step 0 builds obs_1
    # with [0, pi] then freezes to [pi, pi] (cmd 0); step 1 builds obs_2 with [pi, pi], then advances and restarts at
    # [0, pi] (walk after stand); obs_3 = [0, pi]; obs_4 = [0, pi] + one advance
    dp = 2 * np.pi * 0.02 * ad.gait_freq
    want = [[0.0, np.pi], [np.pi, np.pi], [0.0, np.pi], [dp, np.pi + dp]]
    for k, ph in enumerate(want):
        assert np.allclose(obs[k][PH], np.concatenate([np.cos(ph), np.sin(ph)]), atol=1e-9), (k + 1, obs[k][PH])
