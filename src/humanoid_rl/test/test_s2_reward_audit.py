"""PRE-REGISTERED (2026-12-05, user decision; committed BEFORE any reward change): the S2 training reward must make
walking clearly better than a statue under every move command, and standing better than moving only at a zero command
(INC-0079: under w1 a statue earned 86 % of a walker's return under a forward 0.3 command).

Judged variant: g1plus_walk_env.S2_TRAIN_VARIANT (the variant the next S2 retrain uses; 'w1' if the constant does not
exist yet). Physics: the stock Playground G1 env (v4a's model, the only model with a walking policy in this repo) with
the judged variant's reward config and the rl_walk_policy_legs caps; MJX/warp on CPU, from rest, no pushes, no noise,
arms at the default pose, 8 s (400 steps), return = sum of the per-step reward (x dt) up to and including a termination.
Samples (all driven by the stage-1 v4a policy, rl_runs/v4a/policy.json, git-ignored -> skipped when missing):
  WALK  = v4a given the command                       STAND = v4a shown a zero command and a frozen phase ([pi, pi])
  FALL  = zero action (default pose + PD: falls in ~1.3 s)
  zero command: WALK = v4a shown a forward 0.3 command and an advancing phase while the reward's command is zero.
Thresholds (fixed here, never tuned to a result):
  every non-zero command: R_walk >= 2 * R_stand and R_walk > R_fall; and the walk sample moves along the command
    (body-frame displacement >= 0.25 |cmd| x 8 s, so it IS walking);
  zero command: R_stand > R_walk and R_stand > R_fall.
Commands: forward 0.3, forward 0.15, backward -0.25, left 0.2. Right is not tested: v4a does not side-step right
(vy -0.03 for -0.2, INC-0075), so no right-walking sample exists; the reward terms are symmetric in vy.
Slow (one vmapped JIT, ~10-20 min CPU): HUMANOID_LOCK_TESTS=1, nice -n 19, .venv-train."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
V4A = ROOT / "rl_runs/v4a/policy.json"
T = 400
MOVE = [(0.3, 0.0), (0.15, 0.0), (-0.25, 0.0), (0.0, 0.2)]
pytestmark = [pytest.mark.skipif(os.environ.get("HUMANOID_LOCK_TESTS") != "1",
                                 reason="steps the JAX env (CPU, nice 19): HUMANOID_LOCK_TESTS=1"),
              pytest.mark.skipif(not V4A.exists(), reason="needs rl_runs/v4a/policy.json")]


def _audit(variant):
    jax = pytest.importorskip("jax")
    pytest.importorskip("mujoco_playground")
    import jax.numpy as jp
    from humanoid_rl import eval_stage1_core as core
    from humanoid_rl.train import g1plus_walk_env as W
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick

    cfg = W.default_config(variant)
    cfg.upper_body["external"] = True
    cfg.push_config.enable = False
    cfg.noise_config.level = 0.0
    cfg.njmax = 29 * 2 + 8 * 4                                   # stock G1
    env = G1LegsJoystick(config=cfg)
    env._leg_caps = jp.array(W.rl_walk_leg_caps())
    act = core.mlp_act(json.loads(V4A.read_text()))
    ub = jp.asarray(np.asarray(env._default_pose)[np.asarray(env._up_idx)], jp.float32)
    frozen = jp.array([-1.0, -1.0, 0.0, 0.0], jp.float32)            # cos(pi), cos(pi), sin(pi), sin(pi)

    def episode(rcmd, ocmd, mode):
        """mode 0 WALK (obs = env obs), 1 STAND (obs cmd 0 + frozen phase), 2 FALL (zero action),
        3 WALK-at-zero (obs cmd ocmd + own advancing phase)."""
        st = env.reset_from_rest(jax.random.PRNGKey(0), True)
        info = dict(st.info); info["command"] = rcmd; st = st.replace(info=info)
        q0 = st.data.qpos
        yaw0 = 2.0 * jp.arctan2(q0[6], q0[3])

        def body(carry, k):
            st, alive, ret = carry
            o = st.obs["state"]
            own = jp.array([0.0, jp.pi]) + k * st.info["phase_dt"]
            own = jp.concatenate([jp.cos(own), jp.sin(own)])
            o = jp.where(mode == 1, o.at[9:12].set(0.0).at[-4:].set(frozen), o)
            o = jp.where(mode == 3, o.at[9:12].set(ocmd).at[-4:].set(own), o)
            a = jp.where(mode == 2, jp.zeros(12), act({"state": o}))
            info = dict(st.info); info["ub_target"] = ub; info["command"] = rcmd
            st = env.step(st.replace(info=info), a)
            ret = ret + alive * st.reward
            alive = alive * (1.0 - st.done)
            return (st, alive, ret), None
        (st, alive, ret), _ = jax.lax.scan(body, (st, 1.0, 0.0), jp.arange(T))
        d = st.data.qpos[0:2] - q0[0:2]
        c, s = jp.cos(yaw0), jp.sin(yaw0)
        return ret, jp.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]]), alive

    cases = []
    for vx, vy in MOVE:
        for mode in (0, 1, 2):
            cases.append(((vx, vy, 0.0), (vx, vy, 0.0), mode))
    for mode in (1, 2, 3):
        cases.append(((0.0, 0.0, 0.0), (0.3, 0.0, 0.0), mode))
    rc = jp.array([c[0] for c in cases], jp.float32)
    oc = jp.array([c[1] for c in cases], jp.float32)
    md = jp.array([c[2] for c in cases], jp.int32)
    ret, disp, alive = map(np.asarray, jax.jit(jax.vmap(episode))(rc, oc, md))
    out = {}
    for (r, o, m), R, D, A in zip(cases, ret, disp, alive):
        out[(r[:2], m)] = dict(R=float(R), disp=D, alive=bool(A))
    return out


def test_walking_beats_a_statue_under_every_move_command():
    from humanoid_rl.train import g1plus_walk_env as W
    variant = getattr(W, "S2_TRAIN_VARIANT", "w1")
    res = _audit(variant)
    report = {f"{c} mode{m}": round(v["R"], 3) for (c, m), v in res.items()}
    print(variant, report)
    for c in MOVE:
        walk, stand, fall = res[(c, 0)], res[(c, 1)], res[(c, 2)]
        along = float(np.dot(walk["disp"], np.array(c) / np.linalg.norm(c)))
        assert along >= 0.25 * np.linalg.norm(c) * T * 0.02, f"{c}: the walk sample did not walk ({along:.2f} m)"
        assert walk["R"] >= 2.0 * stand["R"], f"{variant} {c}: walk {walk['R']:.2f} < 2 x stand {stand['R']:.2f}"
        assert walk["R"] > fall["R"], f"{variant} {c}: walk {walk['R']:.2f} <= fall {fall['R']:.2f}"
    z = (0.0, 0.0)
    stand, fall, walk = res[(z, 1)], res[(z, 2)], res[(z, 3)]
    assert stand["R"] > walk["R"], f"{variant} zero cmd: stand {stand['R']:.2f} <= walk {walk['R']:.2f}"
    assert stand["R"] > fall["R"], f"{variant} zero cmd: stand {stand['R']:.2f} <= fall {fall['R']:.2f}"
