"""Warm start of the G1+ walk env (31 DoF) from a STOCK-G1 (29 DoF) legs policy such as stage-1 v4a, by network surgery.

Both envs use Playground's G1 joystick observation (joystick.py _get_obs); the G1+ walk model appends its 2 neck joints
and 2 neck actuators AFTER the stock 29 (checked 2026-12-06: same names/order for the first 29, neck_pitch / neck_yaw
last). So every joint-sized block grows 29 -> 31 at its end and everything else keeps its order:
  state (86 -> 90)             : linvel 3, gyro 3, gravity 3, command 3 | q 29 | qd 29 | last_act 12 | phase 4
  privileged_state (199 -> 209): state | gyro, accel, gravity, linvel, global angvel 15 | q 29 | qd 29 | height 1 |
                                 actuator force 29 | foot contact 2 | foot linvel 6 | feet air time 2
Surgery (actions unchanged: 12 legs, tanh-normal head 24):
  * first layer of policy and value: the old input rows go to their new positions, the new (neck) rows are ZERO ->
    at step 0 the warm-started nets compute exactly the stock nets on the same robot state (neck values ignored);
  * observation normaliser: old stats moved with the inputs; new dims mean 0, std 1 (summed variance = count).
Pure numpy (no jax): the Brax containers are rebuilt by the caller (rl_train_stage1.py --init-surgery)."""
from __future__ import annotations

import numpy as np

STOCK_N, PLUS_N = 29, 31


def _layout(n: int, privileged: bool):
    seg = [("base", 12, False), ("q", n, True), ("qd", n, True), ("act", 12, False), ("phase", 4, False)]
    if privileged:
        seg += [("imu", 15, False), ("q2", n, True), ("qd2", n, True), ("height", 1, False), ("force", n, True),
                ("contact", 2, False), ("feet_vel", 6, False), ("air", 2, False)]
    return seg


def index_map(privileged: bool, n_old: int = STOCK_N, n_new: int = PLUS_N):
    """(old_to_new int array of len old_size, new_size): where each old input lands in the new vector."""
    old_to_new, o_new = [], 0
    for (_, size_old, joint), (_, size_new, _) in zip(_layout(n_old, privileged), _layout(n_new, privileged)):
        old_to_new.extend(o_new + i for i in range(size_old))       # joint blocks: the old joints first, extras last
        o_new += size_new
    return np.asarray(old_to_new), o_new


def sizes(privileged: bool, n: int) -> int:
    return sum(s for _, s, _ in _layout(n, privileged))


def widen_first_layer(kernel, old_to_new, new_size):
    k = np.asarray(kernel)
    if k.shape[0] != len(old_to_new):
        raise ValueError(f"first layer has {k.shape[0]} inputs, the stock layout {len(old_to_new)}")
    out = np.zeros((new_size, k.shape[1]), k.dtype)
    out[old_to_new] = k
    return out


def widen_stats(mean, std, summed_variance, count: float, old_to_new, new_size):
    m = np.zeros(new_size, np.asarray(mean).dtype)
    s = np.ones(new_size, np.asarray(std).dtype)
    sv = np.full(new_size, float(count), np.asarray(summed_variance).dtype)
    m[old_to_new], s[old_to_new], sv[old_to_new] = np.asarray(mean), np.asarray(std), np.asarray(summed_variance)
    return m, s, sv


def first_layer_name(params) -> str:
    return sorted(params["params"], key=lambda k: int(k.split("_")[-1]))[0]


def surgery(policy, value, mean: dict, std: dict, summed_variance: dict, count: float):
    """Numpy trees in, numpy trees out: (policy, value, mean, std, summed_variance) for the G1+ obs sizes."""
    import copy
    maps = {"state": index_map(False), "privileged_state": index_map(True)}
    policy, value = copy.deepcopy(policy), copy.deepcopy(value)
    for params, key in ((policy, "state"), (value, "privileged_state")):
        layer = params["params"][first_layer_name(params)]
        layer["kernel"] = widen_first_layer(layer["kernel"], *maps[key])
    out_m, out_s, out_v = {}, {}, {}
    for key, (o2n, n) in maps.items():
        out_m[key], out_s[key], out_v[key] = widen_stats(mean[key], std[key], summed_variance[key], count, o2n, n)
    return policy, value, out_m, out_s, out_v


# ---------------------------------------------------------------------------------------------------- S2 w2 -> w3
W3_HEADING_AT = 90        # w3 appends the heading error to the 90 state inputs; the privileged state = state 91 + rest


def insert_rows(kernel, at: int, n: int = 1):
    k = np.asarray(kernel)
    return np.concatenate([k[:at], np.zeros((n,) + k.shape[1:], k.dtype), k[at:]])


def insert_stats(mean, std, summed_variance, count: float, at: int, n: int = 1):
    ins = lambda x, v: np.concatenate([np.asarray(x)[:at], np.full(n, v, np.asarray(x).dtype), np.asarray(x)[at:]])
    return ins(mean, 0.0), ins(std, 1.0), ins(summed_variance, float(count))


def w2_to_w3(policy, value, mean: dict, std: dict, summed_variance: dict, count: float):
    """A G1+ w2 checkpoint (state 90 / privileged 209) -> w3 (91 / 210): a ZERO first-layer row at input 90 of both nets,
    normaliser mean 0 / std 1 / summed variance = count there. With heading 0 the nets compute exactly the w2 nets."""
    import copy
    policy, value = copy.deepcopy(policy), copy.deepcopy(value)
    for params, n_old in ((policy, 90), (value, 209)):
        layer = params["params"][first_layer_name(params)]
        if np.shape(layer["kernel"])[0] != n_old:
            raise ValueError(f"first layer has {np.shape(layer['kernel'])[0]} inputs, w2 has {n_old}")
        layer["kernel"] = insert_rows(layer["kernel"], W3_HEADING_AT)
    out_m, out_s, out_v = {}, {}, {}
    for key in ("state", "privileged_state"):
        out_m[key], out_s[key], out_v[key] = insert_stats(mean[key], std[key], summed_variance[key], count,
                                                          W3_HEADING_AT)
    return policy, value, out_m, out_s, out_v
