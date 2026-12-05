"""INC-0077 follow-up (guard): the stage-2 LIVE loop must feed the action slots with the training env's timing. Neither
slot is covered by test_live_obs.py's parity test (it steps with all-zero actions).
  * legs: Playground's step() builds the obs BEFORE last_act <- (clipped) leg action, so obs[k] holds legs of a[k-2];
  * upper: G1TrackEnv.step sets info['last_upper'] = action[12:] BEFORE super().step builds the obs, so obs[k] holds
    the upper part of a[k-1].
Checked 2026-12-05 by reading both envs; this pins the live loop (runtime/stage2_policy.LivePolicyLoop) to it."""
import numpy as np

from humanoid_rl.runtime.live_obs import LiveObsBuilder, RobotState
from humanoid_rl.runtime.obs_layout import STAGE2, slices
from humanoid_rl.runtime.stage2_policy import N_LEGS, LivePolicyLoop

D = np.linspace(-0.3, 0.3, 29)


class _Pol:
    """Deterministic, distinct actions per call; targets() like Stage2Policy without clipping (wide limits)."""
    scale, res = 0.5, 0.5

    def __init__(self):
        self.k, self.default = 0, D

    def act(self, obs):
        self.k += 1
        return np.full(29, 0.01 * self.k) + np.arange(29) * 1e-4

    def targets(self, a, ref_upper):
        legs = self.default[:N_LEGS] + self.scale * a[:N_LEGS]
        upper = np.asarray(ref_upper) + self.res * a[N_LEGS:]
        return np.concatenate([legs, upper]), (legs - self.default[:N_LEGS]) / self.scale


def test_live_loop_action_slots_have_the_envs_timing():
    pol, s = _Pol(), slices(STAGE2)
    loop = LivePolicyLoop(pol, LiveObsBuilder(D))
    st = RobotState(q=D.copy(), qd=np.zeros(29), linvel=np.zeros(3), gyro=np.zeros(3), gravity=np.array([0, 0, -1.0]))
    acts, obs = [], []
    for k in range(6):
        loop.tick(st, 0.75, None, False)
        obs.append(loop.last_obs.copy())
        acts.append(np.full(29, 0.01 * (k + 1)) + np.arange(29) * 1e-4)
    for k in range(6):
        want_leg = acts[k - 2][:N_LEGS] if k >= 2 else np.zeros(N_LEGS)
        want_up = acts[k - 1][N_LEGS:] if k >= 1 else np.zeros(29 - N_LEGS)
        assert np.allclose(obs[k][s["last_leg_act"]], want_leg), k
        assert np.allclose(obs[k][s["last_upper"]], want_up), k
