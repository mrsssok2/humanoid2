"""NumPy port of unitree_rl_gym deploy/pre_train/g1/motion.pt (ActorCriticRecurrent, exported with its LSTM state
inside the module): LSTM(47 -> 64, 1 layer, PyTorch gate order i, f, g, o) -> Linear(64, 32) -> ELU -> Linear(32, 12).
No observation normalisation. The LSTM state persists between calls; reset() zeroes it (as a freshly loaded module)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from humanoid_common.joints import LEG_JOINTS

ROOT = Path(__file__).resolve().parents[4]
NPZ = ROOT / "third_party/unitree_g1_motion.npz"

# deploy/deploy_mujoco/configs/g1.yaml (pinned commit 276801e); order = LEG_JOINTS = Unitree's MJCF actuator order
DEFAULT = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2)
KP = np.array([100, 100, 100, 150, 40, 40] * 2, float)
KD = np.array([2, 2, 2, 4, 2, 2] * 2, float)
ACTION_SCALE = 0.25
ANG_VEL_SCALE, DOF_POS_SCALE, DOF_VEL_SCALE = 0.25, 1.0, 0.05
CMD_SCALE = np.array([2.0, 2.0, 0.25])
PERIOD_S = 0.8
CTRL_DT = 0.02
JOINTS = LEG_JOINTS
assert tuple(JOINTS) == tuple(f"{s}_{j}_joint" for s in ("left", "right") for j in
                              ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class UnitreeG1Policy:
    def __init__(self, npz=NPZ):
        d = np.load(npz)
        self.w_ih, self.w_hh, self.b = d["w_ih"], d["w_hh"], d["b_ih"] + d["b_hh"]
        self.a0_w, self.a0_b, self.a2_w, self.a2_b = d["a0_w"], d["a0_b"], d["a2_w"], d["a2_b"]
        self.H = self.w_hh.shape[1]
        if self.w_ih.shape != (4 * self.H, 47) or self.a2_w.shape[0] != 12:
            raise ValueError(f"unexpected shapes {self.w_ih.shape} {self.a2_w.shape}")
        self.reset()

    def reset(self):
        self.h = np.zeros(self.H)
        self.c = np.zeros(self.H)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        z = self.w_ih @ obs + self.w_hh @ self.h + self.b
        H = self.H
        i, f, g, o = _sig(z[:H]), _sig(z[H:2 * H]), np.tanh(z[2 * H:3 * H]), _sig(z[3 * H:])
        self.c = f * self.c + i * g
        self.h = o * np.tanh(self.c)
        x = self.a0_w @ self.h + self.a0_b
        x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))     # ELU(alpha=1)
        return self.a2_w @ x + self.a2_b


def gravity_in_body(quat_wxyz) -> np.ndarray:
    """deploy_mujoco.get_gravity_orientation: world gravity direction (0, 0, -1) in the body frame."""
    w, x, y, z = quat_wxyz
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])


def build_obs(ang_vel_body, quat_wxyz, cmd, q_legs, dq_legs, last_action, t_s) -> np.ndarray:
    """47-dim observation exactly as deploy_mujoco.py: phase from the elapsed time since the policy started."""
    phase = (t_s % PERIOD_S) / PERIOD_S
    return np.concatenate([np.asarray(ang_vel_body) * ANG_VEL_SCALE, gravity_in_body(quat_wxyz),
                           np.asarray(cmd) * CMD_SCALE, (np.asarray(q_legs) - DEFAULT) * DOF_POS_SCALE,
                           np.asarray(dq_legs) * DOF_VEL_SCALE, last_action,
                           [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]])


def targets(action) -> np.ndarray:
    return np.asarray(action) * ACTION_SCALE + DEFAULT
