#!/usr/bin/env python3
"""Diagnostic (not a gate): stage-1 v4a in its OWN training env (Playground G1 legs env, MJX, JAX on CPU) vs the same
policy on the same stock model in plain CPU MuJoCo (humanoid_rl.unitree.s0_eval, 'g1stock'). Same schedules
(2 s stand -> 10 s walk -> 8 s zero), arms still (stand pose), no pushes / DR. Metric for both: pelvis xy displacement
over the walk window [4, 12] s, rotated into the start heading, / 8 s.
    .venv-train/bin/python scripts/diag_v4a_mjx_vs_cpu.py OUT.json   (CPU only; nice -n 19)"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]
SCHED = {"forward": (0.3, 0.0), "backward": (-0.3, 0.0), "left": (0.0, 0.2), "right": (0.0, -0.2)}
T_S, DT = 20.0, 0.02


def window_v(xy, yaw0, t):
    i0, i1 = int(round(4.0 / DT)) - 1, int(round(12.0 / DT)) - 1
    w = (xy[i1] - xy[i0]) / (t[i1] - t[i0])
    c, s = math.cos(yaw0), math.sin(yaw0)
    return float(c * w[0] + s * w[1]), float(-s * w[0] + c * w[1])


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def mjx_runs(policy):
    import jax
    import jax.numpy as jp
    from humanoid_rl import eval_stage1_core as core
    from humanoid_rl.disturbance import Generator
    env = core.eval_env("v4a")
    act = core.mlp_act(json.loads(Path(policy).read_text()))
    T = int(round(T_S / DT))
    ub = Generator(env.up_names, seed=1000, kind="hold_default").sequence(T, env.dt).astype(np.float32)

    def episode(key, cmd_seq):
        st = env.reset_from_rest(key, True)

        def body(st, x):
            u, c = x
            info = dict(st.info)
            info["ub_target"], info["command"] = u, c
            st = env.step(st.replace(info=info), act(st.obs))
            return st, (st.data.qpos[0:7], st.done)
        _, out = jax.lax.scan(body, st, (jp.asarray(ub), cmd_seq))
        return out
    ep = jax.jit(episode)
    res = {}
    for name, (vx, vy) in SCHED.items():
        cmd = np.zeros((T, 3), np.float32)
        t = (np.arange(T) + 1) * DT
        cmd[(t >= 2) & (t < 12)] = [vx, vy, 0.0]
        q, done = (np.asarray(a) for a in ep(jax.random.PRNGKey(0), jp.asarray(cmd)))
        res[name] = dict(v=window_v(q[:, :2], yaw_of(q[0, 3:7]), t), done=bool(done.any()),
                         env_dt=float(env.dt), impl=str(getattr(env._config, "impl", "?")))
        print("MJX", name, res[name], flush=True)
    return res


def cpu_runs():
    from humanoid_rl.unitree import s0_eval as S
    res = {}
    for name, (vx, vy) in SCHED.items():
        rows = [[0, 0, 0, 0], [2, vx, vy, 0], [12, 0, 0, 0]]
        r = S.run_episode("g1stock", rows, T_S, gate=False, adapter=S.V4aAdapter())
        q0 = None
        res[name] = dict(v=window_v(r["xy"], r["yaw"][0], r["t"]), done=bool(r["fall"][-1]))
        print("CPU", name, res[name], flush=True)
    return res


if __name__ == "__main__":
    out = dict(policy="rl_runs/v4a/policy.json", cpu=cpu_runs(), mjx=mjx_runs(ROOT / "rl_runs/v4a/policy.json"))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
